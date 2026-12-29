# Dynamic BVH

Status: implemented (`src/core/InstancedBVH.ts`, `src/features/BVH.ts`, BVH selection in `src/features/FrustumCulling.ts`). Raycasting has its own spec: [raycasting](raycasting.md).

Legacy sources: `src/core/InstancedMeshBVH.ts`, `src/core/feature/FrustumCulling.ts` (`BVHCulling`), BVH hooks in `Instances.ts`, `Capacity.ts`, `InstancedEntity.ts`, `InstancedMesh2.setMatrixAt`; tests `tests/browser/spatial.test.ts`, `hot-paths.test.ts`, `closed-issues.test.ts`, `tests/regressions.ts`; benchmarks `benchmarks/core/bvh.bench.ts`.

Files: `src/core/InstancedBVH.ts` (tree operations and queries), `src/core/LeafBounds.ts` (what each leaf box encloses, leaf box math and outward rounding), `src/core/BoxIndex.ts` (changes, when leaves become loose, get a group or a new tree), `src/core/BoxSlots.ts` (slots of the leaves), `src/core/BoxBuild.ts` (a tree built over several selections), `src/core/BoxNodes.ts` (boxes of the nodes), `src/core/BoxQueries.ts` (traversals), `src/core/ChangeList.ts`, `src/utils/boxNodes.ts` (node layout), `src/utils/nodeHomes.ts` (when a leaf is too far from its node), `src/utils/positionSort.ts` (Morton order), `src/utils/frustumPlanes.ts`, `src/utils/matrixArray.ts` (LOD camera in mesh space), `src/features/BVH.ts` (creation, disposal), `src/features/FrustumCulling.ts` (BVH selection), `src/features/Instances.ts`, `src/features/Capacity.ts`, `src/features/Accessor.ts`, `src/core/InstancedEntity.ts` (maintenance), `src/core/InstancedMesh2.ts` (`bvh` accessor, geometry accessor), `src/index.ts`.

## Scope

In: creation and disposal, automatic maintenance (insert, delete, clear, move, capacity), BVH frustum selection, the `InstancedBVH` queries. LOD selection through the BVH (`InstancedBVH.selectLevels`, internal) is specified in [lod](lod.md). Out (each with its own feature): sorting of BVH-selected IDs ([sorting](sorting.md)), clone/copy/serialization (the BVH is never copied).

## Public API

```ts
interface BVHParams {
  margin?: number;              // @default 0
  getBBoxFromBSphere?: boolean; // @default false
  accurateCulling?: boolean;    // @default true
}

interface InstancedMesh2 {
  computeBVH(config?: BVHParams): void;
  disposeBVH(): void;
  bvh: InstancedBVH | null;     // accessor
  autoUpdateBVH: boolean;       // @default true
}

class InstancedBVH {            // exported as a type; constructed only by computeBVH
  readonly target: InstancedMesh2;
  readonly margin: number;
  accurateCulling: boolean;     // accessor
  create(): void;
  insert(id: number): void;
  insertRange(ids: number[]): void;
  move(id: number): void;
  delete(id: number): void;
  clear(): void;
  has(id: number): boolean;
  getBoxAt(id: number, box: Box3): Box3 | null;               // leaf box, margin included
  visitBoxes(depth: number, onBox: (box: Box3) => void): void; // boxes of one depth, to draw the tree
  frustumCulling(projScreenMatrix: Matrix4, onFrustumIntersection: (id: number) => void, coordinateSystem?: CoordinateSystem, reversedDepth?: boolean): void;
  raycast(raycaster: Raycaster, onIntersection: (id: number) => void): void;
  intersectBox(target: Box3, onIntersection: (id: number) => boolean): boolean;
}
```

Differences from legacy:

1. `computeBVH` keeps legacy semantics: an existing BVH keeps its identity and configuration and is rebuilt; call `disposeBVH()` first to change the configuration.
2. Class `InstancedBVH` (legacy `InstancedMeshBVH`), exported as a type. An empty population builds an empty structure (legacy threw).
3. `bvh.js` and its objects (`bvh`, `nodes`, the nodes given to callbacks) are gone: `has` and `getBoxAt` read the leaves, `visitBoxes` the tree, and every callback receives an ID.
4. `bvh` is an accessor and `accurateCulling` has a setter: both increment `_selectionVersion`, so the selection cache never reuses a result computed with another structure or test.
5. `margin` must be finite and `>= 0`; otherwise `computeBVH` throws `RangeError` before creating anything.
6. `frustumCulling` gains optional `coordinateSystem` (default `WebGLCoordinateSystem`) and `reversedDepth` (default `false`); legacy hardcoded WebGL.
7. `insertRange` equals one `insert` per ID, without a warning.
8. `addInstances` does not warn when called without a creation callback while a BVH exists.
9. Assigning a different `mesh.geometry` disposes the BVH; `create()` re-reads the current geometry bounds.
10. With LOD levels, leaves bound the owner geometry as in legacy.
11. `geoBoundingBox` is removed from the public API: it was the culling box the leaves were built from (for skinned meshes the skin culling box, not the geometry box). `LeafBounds` keeps an internal copy, filled by each build.

## Contracts

### Structure

- Every active ID (hidden included) has exactly one leaf; removed and never-used IDs have none (`has(id)`).
- Leaf box: mesh-local AABB of the instance, expanded by `margin`. The bounds are those of the mesh geometry, also with LOD levels, whose geometries must lie inside them ([LOD](lod.md)). Box mode: `c' = A c + t`, `e' = |A| e` from the geometry box center/extents. Sphere mode: `center' = t`, `radius' = r · maxScale` (max column length of `A`); it needs a geometry sphere centered at the origin, otherwise a warning is logged and box mode is used, as in legacy (an off-center sphere would need the same center transform as box mode and give a looser box). Stored bounds are moved outward (see Precision). TRS with negative, nonuniform and zero scales; shear out of contract. Per-leaf math reads the matrix array into locals and calls module-level functions that take numbers (no `SphereTarget` object, no scratch arrays).
- Precision: boxes are `Float32Array`, computed in doubles from the float32 matrix, margin included. Each coordinate `v` is written as `v ∓ (|v| · 2⁻²³ + 2⁻¹⁴⁹)` and rounded to nearest when stored: the shift is at least one float32 ulp of `v` (one subnormal step below the normal range), so the stored box contains the double box with at least half an ulp to spare, also for zeros and subnormal values, and is 0.5 to 2.5 ulps wider. Leaf boxes therefore contain every point of the instance box (raycast candidates, `intersectBox`, LOD level proofs). Frustum planes and rays are doubles. Accurate culling moves each plane by `margin · (|nx| + |ny| + |nz|)`, which equals testing the box without the margin, so culling is exact up to the outward rounding of the boxes.
- Empty geometry bounds (box, or sphere in sphere mode): no leaves are created and `insert`/`move` do nothing; queries and selection return nothing.
- Layout: leaves are slots of flat typed arrays (ID, state, box). The first slots are the tree: sorted along a Morton curve through the instance positions, every eight slots form a node, every eight nodes a node of the level above, down to one root node, without links. Boxes are stored per node as `minX[8] maxX[8] … maxZ[8]`, so one node test reads consecutive memory. The slots after the tree are loose leaves, tested one by one. Groups of leaves added after the build have nodes at the end of the tree, whose slots can be vacant. A state holds whether the slot is occupied and whether its instance is visible, so selections read no other per-instance data.
- `create()` reads the current geometry bounds (computing missing ones) and builds everything. Up to 64 leaves are left loose, since testing them is as fast as walking a tree.
- `insert`, `move`, `delete`, `clear` and visibility changes cost a few array writes. New boxes are computed by the next selection or query, once per changed ID; when more than a quarter of the leaves changed, slots are visited in memory order instead of following the list of changes.
  - `insert` appends a loose leaf; `delete` empties its slot.
  - A moved leaf inside the box of its node changes nothing above it. Boxes of nodes of leaves are expanded by `margin` too, so moves shorter than it leave the tree unchanged. Otherwise the boxes from its node to the root are computed again by the next selection or query. Nodes that leaves left have boxes that are only too large: up to 512 of them are updated at once, the others by the following ones.
  - A leaf farther than 1.5 times the radius of its node from the center it had when the tree was built becomes loose, so it does not stretch the boxes above it.
  - When 64 or more loose leaves stopped growing in number, they are sorted along a Morton curve and get nodes at the end of the tree: a group, so instances that jump together are skipped together. This happens in the refresh after a jump, not in the same one. Leaves that moved out of their node in small steps, or out of a group made up to 60 to 120 selections before, stay loose: they would leave the next group too.
  - Groups and loose leaves may take up to a quarter of the number of leaves (at least 64). Beyond it, groups with vacant slots are dissolved if at least half of the slots added since the build are vacant. Otherwise the tree is built again, or given up if it lasted less than 90 selections: every leaf is then loose until 60 consecutive selections with at most 1/16 of the leaves changed. That wait doubles each time a tree does not last, up to 3,840, and starts over when one does.
- A tree that replaces another one is built over about 35 selections while the old one keeps answering, so that none of them takes much longer than the others. Each does a fixed share of the work, whatever the time it takes; one with many changes after one without does none. With groups it starts at two thirds of the limit, before the slots run out. IDs changed meanwhile are listed, and updated when the new tree takes over; those that moved away after they were sorted are left out of their node and become loose. If more than a quarter of the leaves did, the build is dropped and the tree given up.
  - The first such build allocates a second set of slots, about 57 bytes per instance of the capacity, kept for the next ones. Structures that never need one don't allocate it.
  - `computeBVH()`, `clear()`, a capacity change and `insert` without a free slot drop the build in progress. All but `clear()` build everything at once.

### Maintenance

- `addInstances`: `initializeInstance` inserts each ID after its matrix is committed. A commit inside the creation callback reaches `move` before the leaf exists and is a no-op.
- `removeInstances`: deletes the leaf. `clearInstances`: clears the tree.
- `resizeCapacity`: the arrays are reallocated and the next selection or query builds the structure again. Assigning a structure to `mesh.bvh` reads the capacity and the visibility again, which it does not follow while unassigned.
- Matrix commits with `autoUpdateBVH === true` call `move(id)`: `setMatrixAt`, `InstancedEntity.updateMatrix`, `InstancedEntity.updateMatrixPosition` (and therefore `updateInstances`/`updateInstancesPosition`). The check is `mesh._bvh !== null && mesh.autoUpdateBVH`, one branch per commit.
- With `autoUpdateBVH === false` the user keeps every leaf around its instance by calling `bvh.move(id)` when needed; re-enabling it fixes only IDs committed afterwards; `computeBVH()` rebuilds everything. A change that keeps the instance inside its leaf box needs no `move`: a rotation that moves no point farther than the margin stays inside the fat box, which culling tests with `accurateCulling: false` (with `true` it tests the box without the margin) and LOD level proofs always use. Selection, proven LOD levels and raycasting through a stale BVH can miss or misplace moved instances.
- Animated bounds (skinning, morph bake): the culling bounds are computed when they change, never by selection or raycasting: `setAnimationBake` (also `null`), `addClip`/`addFrames` on a bake in use (the bake holds every mesh playing it weakly, from `setAnimationBake` to `dispose` of the mesh, and updates each one in the call), `computeSkinBoundingBox`, `computeSkinBoundingBoxFromClips`, `expandSkinBoundingBox`, `setSkinBoundingBox`, `initSkeleton` and an owner geometry change with a morph bake; moving the mesh changes none of them. Each one rebuilds the BVH only when the bounds differ from those its leaves were built from: the box, and the sphere radius when the leaves are sphere boxes. A sphere off the origin falls back to box leaves at that build, with one warning, and later selections reuse them.
- Assigning a different geometry while a BVH exists disposes it (`bvh = null`, linear selection and raycasting) until `computeBVH()` is called again. In-place geometry or bounds changes require `computeBVH()`. Updating the existing leaves for the new geometry instead of disposing is a later evaluation.

### Selection

- `performFrustumCulling` uses the BVH when `bvh !== null`, otherwise the linear sphere test. `BVHCulling` (internal, in `FrustumCulling.ts` next to `linearCulling`) calls `InstancedBVH.select` with `projection · viewInverse · matrixWorld`, the camera `coordinateSystem` and `reversedDepth`.
- Planes `0 <= z <= w` are used for `WebGPUCoordinateSystem` or `reversedDepth`, `-w <= z <= w` otherwise. The traversal carries a mask of the planes a node crosses: planes that contain it are not tested below it, and the IDs of a node inside all of them are copied from its slots without tests. Nothing is allocated per selection.
- Visible IDs are written into the draw-index prefix first; then `onFrustumEnter(id, camera)`, when set, is called for each and the rejected ones are removed in place. No selection state is kept outside the arrays of the mesh, so selecting another mesh from `onFrustumEnter` is safe; selecting the same mesh is not.
- Result: the visible active IDs whose (tight) box intersects the frustum, in tree order: equal to `Frustum.intersectsBox(geometryBox.applyMatrix4(matrix))` for margin 0 or `accurateCulling` away from float32 rounding of boxes, a superset (fat boxes) with margin and without `accurateCulling`. It differs from the linear path (sphere test) by design. A box touching a plane is inside, as in three.js.
- `count` and the index-buffer version are updated as in the linear path, so the whole prefix uploads. The selection cache ([ARCHITECTURE §4](../ARCHITECTURE.md#mesh-adapters)) is invalidated by matrix commits (matrix version), lifecycle (`_selectionVersion`), `computeBVH`, `disposeBVH`, `bvh` assignment and `accurateCulling` changes (`_selectionVersion`).
- Every camera and pass (main, shadow, each point-light face) traverses the same tree with its own frustum.

### Queries on `InstancedBVH`

- Leaves of skinned meshes are built from the cube around the skin culling sphere instead of its box, so they contain the sphere that raycasting tests.
- `raycast(raycaster, cb)` and `intersectBox(box, cb)` work in mesh-local space, as in legacy, and report candidate IDs from leaf boxes (fat boxes when `margin > 0`). `intersectBox` stops calling when `cb` returns `true` and returns whether it did.
- `frustumCulling(projScreenMatrix, cb, coordinateSystem, reversedDepth)` is the legacy callback query. Unlike selection it reports hidden IDs too, as the other queries.
- Queries collect their results before the first callback, which can change the mesh and start other queries on it.

## Backend impact

CPU only. The BVH changes which IDs reach the draw-index prefix, uploaded exactly like linear results on all three configurations. Native WebGPU and the fallback use `WebGPUCoordinateSystem` cameras, classic WebGL `WebGLCoordinateSystem`; reversed depth is honored wherever three.js enables it.

## Test plan

CPU (`tests/unit/bvh.test.ts`, `tests/unit/bvh-culling.test.ts`, `tests/unit/box-index.test.ts`, `tests/unit/leaf-bounds.test.ts`; references `Box3.applyMatrix4`, `Sphere.applyMatrix4`, `Frustum.intersectsBox`):

- Leaf boxes containing references, within float32 rounding, for rotation, negative, nonuniform and zero scales, centered and off-center geometry, box and sphere mode (off-center sphere: warning and box mode), margin; repeated `updateMatrixPosition` at decimal coordinates far from the origin does not drift and keeps the box around the reference.
- Growth across the allocation boundary and shrink; add (with and without callback), remove, reuse of freed IDs, clear, empty and sparse populations: every active ID has one leaf, removed IDs none.
- Movement through `setMatrixAt`, `updateMatrix`, `updateMatrixPosition`, `updateInstances(Position)`: the leaf box follows; `autoUpdateBVH = false` leaves the leaf, `computeBVH()` repairs it.
- Selection parity with the box reference: perspective and orthographic cameras, zoom changes, `WebGLCoordinateSystem`, `WebGPUCoordinateSystem`, `reversedDepth`, transformed (rotated, nonuniformly scaled) parent, tangency and ±1e-4 offsets on all six planes, zero-size geometry on the planes, hidden/removed/reused IDs, `onFrustumEnter`, empty and all-hidden populations, margin with and without `accurateCulling`, a camera moving between calls.
- Selection cache: `computeBVH`, `disposeBVH`, `bvh` assignment and `accurateCulling` changes cause reselection with unchanged camera and matrices.
- Animated bounds: repeated selections and raycasts of skinned and morph-baked meshes never rebuild the BVH nor warn again, box and sphere mode, off-center bounds included; each event above rebuilds it once when the bounds change, not after a bake is replaced or removed; copies follow the bake of their source.
- Assigning a different geometry disposes the BVH; reassigning the same one keeps it; `computeBVH()` after in-place bounds changes uses the new bounds; empty geometry bounds select nothing, no `NaN`.
- Invalid margins throw without creating a BVH.
- `intersectBox` membership vs a leaf-box reference and early stop; `InstancedBVH.raycast` candidates contain every reference hit; `frustumCulling` query parity for both conventions and reversed depth; queries started and capacity changed from callbacks.
- Structure (`tests/unit/box-index.test.ts`, 1,000 instances): slots, states and node boxes agree with the instances, and selection and queries with a test of every box, after few and many moves inside and outside the margin, leaves becoming loose, groups made, reused and dissolved, new trees, trees given up and built again, removals, insertions without a selection between them, visibility and capacity changes. Random sequences of all of them, compared after each step. During a build: every kind of change in each of its selections, moves of all instances, and everything that drops it.
- Levels of nodes: the boxes of a node contain those below it after every change, and are equal to their union once no more changes come.

GPU (`tests/browser/`, WebGLRenderer and WebGPURenderer fallback/`forceWebGL`; native WebGPU suite):

- With a BVH: instances inside the frustum are drawn and outside ones are not; move one across the boundary and render again, checking new and vacated pixels; `disposeBVH` and render again.

## Benchmark plan

- `instanced-entity.ts`: `updateInstances`, `updateInstancesPosition`, `addInstances` without BVH, before/after (cost of the BVH branch on commit paths); new cases with a BVH: `computeBVH` (box/sphere, margin 0/1), `setMatrixAt` stationary and relocating (margin 0/1), `removeInstances`, validated with leaf-box containment outside timing.
- `batch-moves.ts`: selection with groups of instances that jump far at once, single jumps and steady traffic: median of the frames without and with a jump, and the 99th percentile. Validated against the box reference.
- `culling.ts`: BVH cases (margin 0; margin > 0 with and without `accurateCulling`) beside the linear ones on the three backends, validated against the box reference. New path: reported against linear, not as a before/after.
