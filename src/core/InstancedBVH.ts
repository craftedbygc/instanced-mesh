import type { CoordinateSystem, Matrix4, Raycaster } from 'three';
import { Box3, WebGLCoordinateSystem, WebGPUCoordinateSystem } from 'three';
import { nodeWidth, readBox } from '../utils/boxNodes.js';
import { frustumPlanesSize, removeBoxMargin, writeFrustumPlanes } from '../utils/frustumPlanes.js';
import { applyInverseSimilarityToPoint, getUniformScaleSqFromArray } from '../utils/matrixArray.js';
import { BoxIndex } from './BoxIndex.js';
import { leafBit, selectBoxes, selectBoxLevels, selectOverlappingBoxes, selectRayBoxes, visibleBit } from './BoxQueries.js';
import type { InstancedMesh2 } from './InstancedMesh2.js';
import { LeafBounds } from './LeafBounds.js';
import type { LODList } from './LODInfo.js';

const _planes = new Float64Array(frustumPlanesSize);
const _box = new Float64Array(6);
const _cameraPosition = new Float64Array(3);
const _visitedBox = new Box3();

/**
 * Dynamic BVH of the instances of an `InstancedMesh2`, in mesh-local space, created by `InstancedMesh2.computeBVH`.
 * Changes are applied by the next selection or query.
 */
export class InstancedBVH {
  /** The mesh whose instances are indexed. */
  public readonly target: InstancedMesh2;
  protected _accurateCulling: boolean;
  /** What every leaf box encloses, read by each build. */
  protected readonly _leaves: LeafBounds;
  protected readonly _index: BoxIndex;
  /** Squared LOD thresholds in mesh-local space. */
  protected _thresholds = new Float64Array(0);
  /** Results of the query in progress; a query started by a callback takes its own array. */
  protected _found: Uint32Array | null = null;

  /**
   * @param margin Expansion of each leaf box.
   * @param getBBoxFromBSphere Builds leaf boxes from the geometry bounding sphere when it is centered at the origin.
   * @param accurateCulling With margin > 0, culling tests leaf boxes without the margin.
   */
  public constructor(target: InstancedMesh2, margin = 0, getBBoxFromBSphere = false, accurateCulling = true) {
    if (!Number.isFinite(margin) || margin < 0) throw new RangeError('BVH margin must be a finite number >= 0.');

    this.target = target;
    this._accurateCulling = accurateCulling;
    this._leaves = new LeafBounds(getBBoxFromBSphere, margin);
    this._leaves.box.copy(target.getCullingBox());
    this._index = new BoxIndex(this._leaves, target._capacity);
  }

  /** Expansion of each leaf box. */
  public get margin(): number {
    return this._leaves.margin;
  }

  /** With margin > 0, culling tests leaf boxes without the margin. */
  public get accurateCulling(): boolean {
    return this._accurateCulling;
  }

  public set accurateCulling(value: boolean) {
    this._accurateCulling = value;
    this.target._selectionVersion++;
  }

  /** Rebuilds the tree from every active instance, reading the current geometry bounds. */
  public create(): void {
    const target = this.target;
    const index = this._index;

    index.clear();
    this._leaves.read(target);

    if (!this._leaves.hasBounds) return;

    for (let id = 0, end = target._instanceIdEnd; id < end; id++) {
      if (target.getActiveAt(id)) {
        index.addPending(id, target.getVisibilityAt(id));
      }
    }

    index.build(target._matrixBuffer.array);
  }

  /** Inserts the leaf of an active ID without a leaf. */
  public insert(id: number): void {
    if (!this._leaves.hasBounds) return;

    this._index.insert(id, this.target.getVisibilityAt(id));
  }

  /** Inserts the leaves of active IDs without a leaf. */
  public insertRange(ids: number[]): void {
    for (let i = 0, l = ids.length; i < l; i++) {
      this.insert(ids[i]);
    }
  }

  /** Updates the leaf box of an ID after a change of its matrix. */
  public move(id: number): void {
    this._index.move(id);
  }

  /** Removes the leaf of an ID. */
  public delete(id: number): void {
    this._index.delete(id);
  }

  /** Removes every leaf. */
  public clear(): void {
    this._index.clear();
  }

  /** Whether an ID has a leaf. */
  public has(id: number): boolean {
    return this._index.has(id);
  }

  /**
   * Writes the leaf box of an ID, margin included, into `box`.
   * @returns `box`, or `null` for IDs without a leaf.
   */
  public getBoxAt(id: number, box: Box3): Box3 | null {
    this.refresh();

    return this._index.readBoxAt(id, box) ? box : null;
  }

  /**
   * Reports the boxes of the nodes `depth` levels below the root, for instance to draw the tree. Leaves above that depth, and those not in
   * a node yet, are reported themselves.
   * @param onBox Receives a box that is reused. It must not change the mesh.
   */
  public visitBoxes(depth: number, onBox: (box: Box3) => void): void {
    this.refresh();

    const leaves = this._index.slots;
    const nodes = leaves.nodes;
    const level = Math.max(0, nodes.depth - Math.max(1, depth));
    const slots = Math.ceil(leaves.treeSlots / nodeWidth ** level);

    if (depth > 0) {
      this.visitSlots(nodes.levels[level], 0, slots, onBox);
    } else {
      this.visitRoot(nodes.levels[level], slots, onBox);
    }

    this.visitSlots(nodes.levels[0], leaves.treeSlots, leaves.treeSlots + leaves.looseCount, onBox);
  }

  /** @internal Rebuilds the tree when the culling bounds of the target differ from those its leaves were built from. */
  public updateBounds(): void {
    const target = this.target;
    const leaves = this._leaves;
    const sameBounds = target.getCullingBox().equals(leaves.box)
      && (!leaves.useSphere || target.getCullingSphere().radius === leaves.radius);

    if (sameBounds) return;

    this.create();
  }

  /** @internal */
  public setVisibleAt(id: number, visible: boolean): void {
    this._index.setVisible(id, visible);
  }

  /** @internal */
  public resize(capacity: number): void {
    this._index.resize(capacity);
  }

  /** @internal Reads the capacity and the visibility of the target, which may have changed while it did not use this BVH. */
  public synchronize(): void {
    const target = this.target;
    const capacity = target._capacity;
    const index = this._index;

    if (index.capacity !== capacity) {
      this.resize(capacity);
    }

    for (let id = 0; id < capacity; id++) {
      index.setVisible(id, target.getVisibilityAt(id));
    }
  }

  /**
   * Reports the IDs whose leaf boxes intersect a frustum, hidden ones included.
   * @param projScreenMatrix Projection, view and mesh world matrix product: the frustum in mesh-local space.
   */
  public frustumCulling(
    projScreenMatrix: Matrix4, onFrustumIntersection: (id: number) => void, coordinateSystem: CoordinateSystem = WebGLCoordinateSystem,
    reversedDepth = false
  ): void {
    const found = this.takeFound();

    this.prepareFrustum(projScreenMatrix, coordinateSystem, reversedDepth);

    const count = selectBoxes(this._index.slots, _planes, leafBit, found);

    for (let i = 0; i < count; i++) {
      onFrustumIntersection(found[i]);
    }

    this._found = found;
  }

  /** @internal Writes the visible IDs whose leaf boxes intersect a frustum into `target`; returns their count. */
  public select(projScreenMatrix: Matrix4, coordinateSystem: CoordinateSystem, reversedDepth: boolean, target: Uint32Array): number {
    this.prepareFrustum(projScreenMatrix, coordinateSystem, reversedDepth);
    return selectBoxes(this._index.slots, _planes, visibleBit, target);
  }

  /**
   * @internal As `select`, into the arrays and counts of `list`. The IDs whose distance level the tree does not prove are written at the end
   * of the first array.
   * @returns Start of those IDs, or -1, without selecting, when the world matrix has a nonuniform or zero scale.
   */
  public selectLevels(
    projScreenMatrix: Matrix4, matrixWorld: Matrix4, cameraMatrixWorld: Matrix4, list: LODList, coordinateSystem: CoordinateSystem,
    reversedDepth: boolean
  ): number {
    const world = matrixWorld.elements;
    const scaleSq = getUniformScaleSqFromArray(world);

    if (!(scaleSq > 0)) return -1;

    const camera = cameraMatrixWorld.elements;
    const thresholds = this.writeLocalThresholds(list, scaleSq);

    applyInverseSimilarityToPoint(world, scaleSq, camera[12], camera[13], camera[14], _cameraPosition);
    this.prepareFrustum(projScreenMatrix, coordinateSystem, reversedDepth);
    return selectBoxLevels(this._index.slots, _planes, _cameraPosition, thresholds, list.arrays, list.counts);
  }

  /** @internal Whether every leaf box contains the instance point at `(x, y, z)`. */
  public boundsContain(x: number, y: number, z: number): boolean {
    const leaves = this._leaves;

    if (leaves.useSphere) return x * x + y * y + z * z <= leaves.radius * leaves.radius;

    const box = leaves.box;
    const min = box.min;
    const max = box.max;

    return x >= min.x && x <= max.x && y >= min.y && y <= max.y && z >= min.z && z <= max.z;
  }

  /**
   * Reports the IDs whose leaf boxes are crossed by a ray between `near` and `far`, hidden ones included.
   * @param raycaster Raycaster whose ray is in mesh-local space.
   */
  public raycast(raycaster: Raycaster, onIntersection: (id: number) => void): void {
    const found = this.takeFound();
    const origin = raycaster.ray.origin;
    const direction = raycaster.ray.direction;

    this.startPass();

    const count = selectRayBoxes(
      this._index.slots, origin.x, origin.y, origin.z, direction.x, direction.y, direction.z, raycaster.near, raycaster.far, found
    );

    for (let i = 0; i < count; i++) {
      onIntersection(found[i]);
    }

    this._found = found;
  }

  /**
   * Reports the IDs whose leaf boxes intersect a box, hidden ones included.
   * @param target Box in mesh-local space.
   * @param onIntersection Returning `true` stops the query.
   * @returns `true` if a callback stopped the query.
   */
  public intersectBox(target: Box3, onIntersection: (id: number) => boolean): boolean {
    const found = this.takeFound();
    const min = target.min;
    const max = target.max;

    this.startPass();
    _box[0] = min.x;
    _box[1] = max.x;
    _box[2] = min.y;
    _box[3] = max.y;
    _box[4] = min.z;
    _box[5] = max.z;

    const count = selectOverlappingBoxes(this._index.slots, _box, found);
    let isStopped = false;

    for (let i = 0; i < count && !isStopped; i++) {
      isStopped = onIntersection(found[i]);
    }

    this._found = found;
    return isStopped;
  }

  /** The box of the root is not stored: no traversal tests it. */
  private visitRoot(boxes: Float32Array, slots: number, onBox: (box: Box3) => void): void {
    const root = new Box3();

    this.visitSlots(boxes, 0, slots, (box) => {
      root.union(box);
    });

    if (!root.isEmpty()) {
      onBox(root);
    }
  }

  private visitSlots(boxes: Float32Array, start: number, end: number, onBox: (box: Box3) => void): void {
    for (let slot = start; slot < end; slot++) {
      if (readBox(boxes, slot, _visitedBox)) {
        onBox(_visitedBox);
      }
    }
  }

  private startPass(): void {
    this._index.startPass(this.target._matrixBuffer.array);
  }

  private refresh(): void {
    this._index.refresh(this.target._matrixBuffer.array);
  }

  private prepareFrustum(projScreenMatrix: Matrix4, coordinateSystem: CoordinateSystem, reversedDepth: boolean): void {
    this.startPass();
    writeFrustumPlanes(projScreenMatrix.elements, reversedDepth || coordinateSystem === WebGPUCoordinateSystem, _planes);

    if (this._accurateCulling && this.margin > 0) {
      removeBoxMargin(_planes, this.margin);
    }
  }

  private takeFound(): Uint32Array {
    const found = this._found;
    const capacity = this._index.capacity;

    this._found = null;
    return found !== null && found.length >= capacity ? found : new Uint32Array(capacity);
  }

  private writeLocalThresholds(list: LODList, scaleSq: number): Float64Array {
    const thresholds = list.thresholds;
    const levelCount = list.levels.length;

    if (this._thresholds.length !== levelCount) {
      this._thresholds = new Float64Array(levelCount);
    }

    const localThresholds = this._thresholds;

    for (let i = 1; i < levelCount; i++) {
      localThresholds[i] = thresholds[i] / scaleSq;
    }

    return localThresholds;
  }
}
