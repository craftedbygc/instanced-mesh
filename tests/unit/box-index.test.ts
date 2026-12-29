import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Box3, BoxGeometry, Frustum, Matrix4, MeshBasicMaterial, OrthographicCamera, PerspectiveCamera, Ray, Raycaster, Vector3, WebGLCoordinateSystem, WebGPUCoordinateSystem } from 'three';
import type { Camera } from 'three';
import { InstancedMesh2 } from '../../src/index.js';
import type { BVHParams } from '../../src/index.js';
import type { BoxIndex } from '../../src/core/BoxIndex.js';
import type { BoxSlots } from '../../src/core/BoxSlots.js';
import type { InstancedBVH } from '../../src/core/InstancedBVH.js';
import { uninstallInstancedRenderer } from '../../src/install/Installation.js';
import { getBoxOffset, getMortonCode, readBox } from '../../src/utils/boxNodes.js';
import { frustumPlanesSize, writeFrustumPlanes } from '../../src/utils/frustumPlanes.js';
import { prepareBufferContext } from '../helpers/prepareBufferContext.js';

const meshes: InstancedMesh2[] = [];
beforeEach(prepareBufferContext);
afterEach(() => {
  for (const mesh of meshes) {
    mesh.dispose();
    mesh.geometry.dispose();
    (mesh.material as MeshBasicMaterial).dispose();
  }
  meshes.length = 0;
  uninstallInstancedRenderer();
});

function random(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

/** `count` instances spread over a flat square of side `size`, with a BVH. */
function create(count: number, next: () => number, config: BVHParams = {}, size = 100): InstancedMesh2 {
  const mesh = new InstancedMesh2(new BoxGeometry(1, 1.5, 0.5), new MeshBasicMaterial(), { capacity: count });
  meshes.push(mesh);
  mesh.addInstances(count, (entity) => {
    entity.position.set((next() - 0.5) * size, (next() - 0.5) * 10, (next() - 0.5) * size);
    entity.rotateY(next() * 6);
    entity.scale.setScalar(0.5 + next());
  });
  mesh.computeBVH(config);
  return mesh;
}

function indexOf(mesh: InstancedMesh2): BoxIndex {
  return (mesh.bvh as unknown as { _index: BoxIndex })._index;
}

function slotsOf(mesh: InstancedMesh2): BoxSlots {
  return indexOf(mesh).slots;
}

function isBuilding(mesh: InstancedMesh2): boolean {
  return (indexOf(mesh) as unknown as { isBuilding: boolean }).isBuilding;
}

/** Selects until the tree in progress takes over. */
function finishBuild(mesh: InstancedMesh2): void {
  let passes = 0;
  for (; isBuilding(mesh); passes++) select(mesh);
  expect(passes).toBeGreaterThan(1);
  expect(passes).toBeLessThan(50);
}

/** Moves single instances far away until a new tree is started. */
function wearOut(mesh: InstancedMesh2, next: () => number): InstancedMesh2 {
  for (let pass = 0; pass < 100; pass++) select(mesh);
  for (let id = 0; !isBuilding(mesh); id += 10) {
    for (let i = 0; i < 10; i++) translate(mesh, id + i, (next() - 0.5) * 60, (next() - 0.5) * 60);
    select(mesh);
  }
  return mesh;
}

function boxAt(boxes: Float32Array, slot: number): Box3 {
  const box = new Box3();
  readBox(boxes, slot, box);
  return box;
}

function readSize(boxes: Float32Array, slot: number): number {
  return boxAt(boxes, slot).getSize(new Vector3()).length();
}

function bvhOf(mesh: InstancedMesh2): InstancedBVH {
  return mesh.bvh as InstancedBVH;
}

function translate(mesh: InstancedMesh2, id: number, x: number, z: number): void {
  const matrix = mesh.getMatrixAt(id, new Matrix4());
  matrix.elements[12] += x;
  matrix.elements[14] += z;
  mesh.setMatrixAt(id, matrix);
}

const camera = new PerspectiveCamera(50, 1.5, 0.5, 60);
camera.position.set(5, 8, 30);
camera.lookAt(0, 0, 0);
camera.updateMatrixWorld(true);

function select(mesh: InstancedMesh2, view: Camera = camera): number[] {
  mesh.updateMatrixWorld(true);
  mesh.performFrustumCulling(view);
  return levelsOf(mesh).flat().sort((a, b) => a - b);
}

/** IDs selected by the last culling, per LOD level. */
function levelsOf(mesh: InstancedMesh2): number[][] {
  const objects = mesh.LODInfo === null ? [mesh] : mesh.LODInfo.objects;
  return objects.map((object) => Array.from(object._indexBuffer.array.subarray(0, object.count)));
}

/** Every selected instance is in the level of its distance. */
function expectLevels(mesh: InstancedMesh2, distances: number[], view: Camera = camera): void {
  const position = new Vector3();
  const wrong: string[] = [];
  select(mesh, view);
  for (const [level, ids] of levelsOf(mesh).entries()) {
    for (const id of ids) {
      const distance = mesh.getPositionAt(id, position).distanceTo(view.position);
      if (distance < distances[level] - 1e-3 || distance > (distances[level + 1] ?? Infinity) + 1e-3) wrong.push(`${id} at ${distance} in level ${level}`);
    }
  }
  expect(wrong).toEqual([]);
}

/** Every slot, node box and lookup agrees with the instances. */
function expectConsistent(mesh: InstancedMesh2): void {
  const index = indexOf(mesh);
  const { ids, states, treeSlots, looseCount } = index.slots;
  const levels = index.slots.nodes.levels;
  const listed: number[] = [];
  let unseen = 0;
  for (let slot = 0; slot < treeSlots + looseCount; slot++) {
    const state = states[slot];
    if (slot < index.slots.treeSize && state !== 3) unseen++;
    if (slot < treeSlots) expect(state).toBeLessThan(4);
    if (state === 0) {
      expect(slot).toBeLessThan(treeSlots);
      expect(readBox(levels[0], slot, new Box3())).toBe(false);
      continue;
    }
    listed.push(ids[slot]);
    expect(state & 3).toBe(mesh.getVisibilityAt(ids[slot]) ? 3 : 2);
  }
  const active: number[] = [];
  for (let id = 0; id < mesh._instanceIdEnd; id++) if (mesh.getActiveAt(id)) active.push(id);
  expect(listed.sort((a, b) => a - b)).toEqual(active);
  expect(index.size).toBe(active.length);
  expect(index.slots.unseenCount).toBe(unseen);
  for (let level = 0, slots = treeSlots; level < index.slots.nodes.depth - 1; level++, slots = Math.ceil(slots / 8)) {
    const parent = new Box3();
    const child = new Box3();
    for (let slot = 0; slot < slots; slot++) {
      if (!readBox(levels[level], slot, child)) continue;
      readBox(levels[level + 1], slot >> 3, parent);
      expect(parent.containsBox(child)).toBe(true);
    }
  }
}

/** Selections and queries equal a test of the box of every instance. */
function expectReference(mesh: InstancedMesh2, view: Camera = camera): void {
  const bvh = bvhOf(mesh);
  mesh.updateMatrixWorld(true);
  const projection = new Matrix4().multiplyMatrices(view.projectionMatrix, view.matrixWorldInverse).multiply(mesh.matrixWorld);
  const frustum = new Frustum().setFromProjectionMatrix(projection);
  const boxes = new Map<number, Box3>();
  for (let id = 0; id < mesh._instanceIdEnd; id++) {
    if (!mesh.getActiveAt(id)) continue;
    const box = bvh.getBoxAt(id, new Box3()) as Box3;
    const exact = mesh.getCullingBox().clone().applyMatrix4(mesh.getMatrixAt(id, new Matrix4())).expandByScalar(bvh.margin);
    expect(box.containsBox(exact.clone().expandByScalar(-1e-3))).toBe(true);
    expect(exact.expandByScalar(1e-3).containsBox(box)).toBe(true);
    boxes.set(id, box);
  }
  const matching = (test: (box: Box3) => boolean): number[] => [...boxes].filter(([, box]) => test(box)).map(([id]) => id);
  const collect = (query: (add: (id: number) => void) => void): number[] => {
    const ids: number[] = [];
    query((id) => ids.push(id));
    return ids.sort((a, b) => a - b);
  };
  const inFrustum = matching((box) => frustum.intersectsBox(bvh.accurateCulling ? box.clone().expandByScalar(-bvh.margin) : box));
  expect(collect((add) => {
    bvh.frustumCulling(projection, add);
  })).toEqual(inFrustum);
  expect(select(mesh, view)).toEqual(inFrustum.filter((id) => mesh.getVisibilityAt(id)));

  const query = new Box3(new Vector3(-9, -3, -12), new Vector3(7, 4, 10));
  expect(collect((add) => {
    bvh.intersectBox(query, (id) => {
      add(id);
      return false;
    });
  })).toEqual(matching((box) => box.intersectsBox(query)));

  for (const [origin, target] of [[new Vector3(-60, 0, -3), new Vector3(60, 0, 5)], [new Vector3(2, 60, 1), new Vector3(2, 0, 1)], [new Vector3(30, 5, 40), new Vector3(0, 0, 0)]]) {
    const ray = new Ray(origin, target.clone().sub(origin).normalize());
    expect(collect((add) => {
      bvh.raycast(new Raycaster(ray.origin, ray.direction), add);
    })).toEqual(matching((box) => ray.intersectsBox(box)));
  }
  expectConsistent(mesh);
}

describe('BoxIndex', () => {
  it.each<BVHParams>([{}, { margin: 0.5 }, { margin: 0.5, accurateCulling: false }, { getBBoxFromBSphere: true }])('selects and queries like a test of every box, in a tree of 1000 (%o)', (config) => {
    const next = random(3);
    const mesh = create(1000, next, config);
    if (config.getBBoxFromBSphere !== true) expectReference(mesh);
    expectConsistent(mesh);
    expect(slotsOf(mesh).nodes.depth).toBe(4);
    expect(slotsOf(mesh).looseCount).toBe(0);
    for (let i = 0; i < 40; i++) mesh.setVisibilityAt(Math.floor(next() * 1000), false);
    for (let i = 0; i < 60; i++) mesh.removeInstances(Math.floor(next() * 1000));
    expectConsistent(mesh);
    if (config.getBBoxFromBSphere !== true) expectReference(mesh);
    const everything = new OrthographicCamera(-500, 500, 500, -500, -500, 500);
    everything.updateMatrixWorld(true);
    expect(select(mesh, everything)).toHaveLength(Array.from({ length: 1000 }, (_value, id) => id).filter((id) => mesh.getActiveAndVisibilityAt(id)).length);
  });

  it('keeps small populations out of a tree', () => {
    const mesh = create(64, random(4), {}, 30);
    expect(slotsOf(mesh).nodes.depth).toBe(0);
    expect(slotsOf(mesh).looseCount).toBe(64);
    expectReference(mesh);
    mesh.removeInstances(0, 63, 20);
    expectReference(mesh);
  });

  it('builds trees of instances at one position', () => {
    const mesh = new InstancedMesh2(new BoxGeometry(), new MeshBasicMaterial(), { capacity: 100 });
    meshes.push(mesh);
    mesh.addInstances(100);
    mesh.computeBVH();
    expect(slotsOf(mesh).nodes.depth).toBeGreaterThan(0);
    expectReference(mesh);
  });

  it.each([0, 1])('follows few and many small moves (margin %s)', (margin) => {
    const next = random(5);
    const mesh = create(1000, next, { margin });
    for (const moved of [5, 40, 1000, 3]) {
      for (let i = 0; i < moved; i++) translate(mesh, i, (next() - 0.5) * 0.3, (next() - 0.5) * 0.3);
      expectReference(mesh);
    }
    expect(slotsOf(mesh).nodes.depth).toBeGreaterThan(0);
  });

  it('keeps node boxes unchanged by moves inside the margin', () => {
    const mesh = create(200, random(6), { margin: 1 });
    select(mesh);
    const nodes = slotsOf(mesh).nodes;
    const before = Array.from(nodes.levels[1]);
    for (let id = 0; id < 10; id++) translate(mesh, id, 0.2, -0.2);
    expectReference(mesh);
    expect(Array.from(nodes.levels[1])).toEqual(before);
    for (let id = 0; id < 10; id++) translate(mesh, id, 30, 30);
    expectReference(mesh);
    expect(Array.from(nodes.levels[1])).not.toEqual(before);
  });

  it('tests the instances that leave their node one by one, whether few or many move', () => {
    const next = random(7);
    const mesh = create(1000, next);
    select(mesh);
    for (let id = 0; id < 20; id++) translate(mesh, id, (next() - 0.5) * 60, (next() - 0.5) * 60);
    expectReference(mesh);
    const looseCount = slotsOf(mesh).looseCount;
    expect(looseCount).toBeGreaterThan(10);
    for (let id = 0; id < 1000; id++) translate(mesh, id, id > 100 && id < 130 ? 40 : 0.01, 0);
    expectReference(mesh);
    expect(slotsOf(mesh).looseCount).toBeGreaterThan(looseCount);
    mesh.removeInstances(0, 1, 2, 3, 120, 125);
    mesh.setVisibilityAt(5, false);
    mesh.setVisibilityAt(700, false);
    expectReference(mesh);
  });

  it('gives the tree up while everything keeps moving far and builds it again once calm', () => {
    const next = random(8);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    for (let step = 0; step < 4; step++) {
      for (let id = 0; id < 1000; id++) translate(mesh, id, (next() - 0.5) * 60, (next() - 0.5) * 60);
      select(mesh);
      expectReference(mesh);
    }
    expect([index.slots.nodes.depth, index.slots.looseCount]).toEqual([0, 1000]);
    for (let pass = 0; pass < 40; pass++) select(mesh);
    for (let id = 0; id < 500; id++) translate(mesh, id, 1, 1);
    for (let pass = 0; pass < 60; pass++) select(mesh);
    expect(isBuilding(mesh)).toBe(false);
    select(mesh);
    select(mesh);
    expect(isBuilding(mesh)).toBe(true);
    expect(index.slots.nodes.depth).toBe(0);
    finishBuild(mesh);
    expect(index.slots.nodes.depth).toBeGreaterThan(0);
    expectReference(mesh);
  });

  it('gives up the next tree when much moves again, and waits longer for another one', () => {
    const next = random(23);
    const mesh = create(1000, next);
    const slots = slotsOf(mesh);
    const moveSome = (count: number): void => {
      for (let i = 0; i < count; i++) translate(mesh, Math.floor(next() * 1000), (next() - 0.5) * 60, (next() - 0.5) * 60);
    };
    const waitForBuild = (): number => {
      let passes = 0;
      for (; !isBuilding(mesh); passes++) select(mesh);
      return passes;
    };
    for (let step = 0; step < 4; step++) {
      moveSome(1000);
      select(mesh);
    }
    expect(waitForBuild()).toBeLessThan(70);
    moveSome(100);
    select(mesh);
    expect(isBuilding(mesh)).toBe(false);
    expect(waitForBuild()).toBeLessThan(70);
    for (let pass = 0; pass < 10; pass++) {
      moveSome(50);
      select(mesh);
    }
    expect(isBuilding(mesh)).toBe(false);
    expect(waitForBuild()).toBeGreaterThan(100);
    expect(slotsOf(mesh)).toBe(slots);
    finishBuild(mesh);
    expect(slotsOf(mesh)).not.toBe(slots);
    expectReference(mesh);
  });

  it('gives a small population no tree once calm', () => {
    const next = random(24);
    const mesh = create(200, next);
    for (let step = 0; step < 4; step++) {
      for (let id = 0; id < 200; id++) translate(mesh, id, (next() - 0.5) * 90, (next() - 0.5) * 90);
      select(mesh);
    }
    mesh.removeInstances(...Array.from({ length: 150 }, (_value, id) => id));
    for (let pass = 0; pass < 70; pass++) select(mesh);
    expect(isBuilding(mesh)).toBe(false);
    expect(slotsOf(mesh).nodes.depth).toBe(0);
    expectReference(mesh);
  });

  it('builds a new tree when an old one has many loose leaves', () => {
    const next = random(9);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    for (let pass = 0; pass < 130; pass++) select(mesh);
    for (let id = 0; id < 400; id++) translate(mesh, id, (next() - 0.5) * 90, (next() - 0.5) * 90);
    const previous = index.slots;
    select(mesh);
    expect(isBuilding(mesh)).toBe(true);
    expect(index.slots).toBe(previous);
    finishBuild(mesh);
    expect(index.slots).not.toBe(previous);
    expect([index.slots.treeSlots, index.slots.looseCount]).toEqual([1000, 0]);
    expectReference(mesh);
  });

  it('applies every kind of change made while a tree is built, in each pass of the build', () => {
    const next = random(25);
    const mesh = wearOut(create(1000, next, {}, 100), next);
    const nodeSizes = (): number => {
      const { levels } = slotsOf(mesh).nodes;
      let sum = 0;
      for (let slot = 0; slot < 125; slot++) if (readBox(levels[1], slot, new Box3())) sum += readSize(levels[1], slot);
      return sum / 125;
    };
    mesh.removeInstances(...Array.from({ length: 40 }, (_value, id) => 900 + id));
    for (let pass = 0; isBuilding(mesh); pass++) {
      const id = pass * 5;
      for (let i = 0; i < 3; i++) translate(mesh, 400 + id + i, (next() - 0.5) * 90, (next() - 0.5) * 90);
      translate(mesh, 700 + pass, 0.01, 0.01);
      mesh.setVisibilityAt(600 + pass, false);
      mesh.setVisibilityAt(650 + (pass >> 1), pass % 2 === 1);
      mesh.removeInstances(800 + pass);
      if (pass % 3 === 0) mesh.addInstances(1, (entity) => entity.position.set((next() - 0.5) * 90, 0, (next() - 0.5) * 90));
      select(mesh);
      expectConsistent(mesh);
    }
    expect(indexOf(mesh).slots.builtSlots).toBeGreaterThan(900);
    expectReference(mesh);
    // Instances that jumped after they were sorted would make their nodes much larger.
    const size = nodeSizes();
    mesh.computeBVH();
    expect(size).toBeLessThan(nodeSizes() * 1.15);
  });

  it('forgets a build when the capacity changes, the tree is cleared or everything is built at once', () => {
    const next = random(26);
    for (const change of [
      (mesh: InstancedMesh2) => mesh.resizeCapacity(1500),
      (mesh: InstancedMesh2) => mesh.clearInstances(),
      (mesh: InstancedMesh2) => {
        mesh.computeBVH();
      },
      (mesh: InstancedMesh2) => mesh.addInstances(700, (entity) => entity.position.set((next() - 0.5) * 90, 0, (next() - 0.5) * 90))
    ]) {
      const mesh = wearOut(create(1000, next), next);
      for (let pass = 0; pass < 10; pass++) select(mesh);
      change(mesh);
      select(mesh);
      expect(isBuilding(mesh)).toBe(false);
      expectReference(mesh);
    }
  });

  it('takes over a tree whose instances were removed while it was built', () => {
    const next = random(27);
    for (const passes of [0, 3, 14, 34]) {
      const mesh = wearOut(create(1000, next), next);
      for (let pass = 0; pass < passes; pass++) select(mesh);
      for (let id = 0; id < 1000; id++) if (id % 200 !== 7) mesh.removeInstances(id);
      expectReference(mesh);
      if (isBuilding(mesh)) finishBuild(mesh);
      expectReference(mesh);
      mesh.addInstances(300, (entity) => entity.position.set((next() - 0.5) * 90, 0, (next() - 0.5) * 90));
      expectReference(mesh);
    }
  });

  it('keeps every instance when all of them move far away while a tree is built', () => {
    const next = random(29);
    const mesh = wearOut(create(1000, next), next);
    const slots = slotsOf(mesh);
    for (let step = 0; isBuilding(mesh); step++) {
      for (let id = 0; id < 1000; id++) translate(mesh, id, (step % 2 === 0 ? 1 : -1) * (100 + id), 0);
      select(mesh);
      expectConsistent(mesh);
    }
    expect(slotsOf(mesh)).toBe(slots);
    expect(slotsOf(mesh).nodes.depth).toBe(0);
    expectReference(mesh);
  });

  it('builds a tree of instances at one position', () => {
    const next = random(30);
    const mesh = create(1000, next);
    for (let step = 0; step < 4; step++) {
      for (let id = 0; id < 1000; id++) translate(mesh, id, (next() - 0.5) * 60, 0);
      select(mesh);
    }
    for (let id = 0; id < 1000; id++) mesh.setMatrixAt(id, new Matrix4());
    for (let pass = 0; pass < 65; pass++) select(mesh);
    finishBuild(mesh);
    expect(slotsOf(mesh).nodes.depth).toBeGreaterThan(0);
    expectReference(mesh);
  });

  it('leaves nodes that are only too large to later selections', () => {
    const next = random(28);
    const mesh = create(8000, next, {}, 300);
    for (let id = 0; id < 8000; id += 9) translate(mesh, id, 1000, 0);
    select(mesh);
    const count = (): number => {
      const { levels } = slotsOf(mesh).nodes;
      let tight = 0;
      for (let slot = 0; slot < 1000; slot++) {
        const union = new Box3();
        for (let i = 0; i < 8; i++) if (readBox(levels[0], slot * 8 + i, new Box3())) union.union(boxAt(levels[0], slot * 8 + i));
        if (union.equals(boxAt(levels[1], slot))) tight++;
      }
      return tight;
    };
    expect(count()).toBeLessThan(950);
    expectConsistent(mesh);
    select(mesh);
    expect(count()).toBe(1000);
    expectReference(mesh);
  });

  it('gives instances that jump together nodes of their own, one selection later', () => {
    const next = random(20);
    const mesh = create(504, next);
    const index = indexOf(mesh);
    const depth = index.slots.nodes.depth;
    for (let id = 100; id < 200; id++) translate(mesh, id, 200, 0);
    select(mesh);
    expect([index.slots.treeSlots, index.slots.looseCount]).toEqual([504, 100]);
    select(mesh);
    expect([index.slots.treeSlots, index.slots.looseCount]).toEqual([608, 0]);
    expect(index.slots.nodes.depth).toBe(depth + 1);
    expectReference(mesh);
  });

  it('does not group instances that keep moving', () => {
    const mesh = create(1200, random(21));
    const index = indexOf(mesh);
    for (let step = 0; step < 60; step++) {
      for (let id = 0; id < 60; id++) translate(mesh, id, 0.7, 0);
      select(mesh);
    }
    expect(index.slots.treeSlots).toBe(1200);
    expect(index.slots.looseCount).toBeGreaterThan(40);
    expectReference(mesh);
    for (let step = 0; step < 4; step++) {
      for (let id = 500; id < 600; id++) translate(mesh, id, step % 2 === 0 ? 300 : -300, 0);
      for (let pass = 0; pass < 3; pass++) select(mesh);
    }
    expect(index.slots.treeSlots).toBe(1304);
    expect(index.slots.looseCount).toBeGreaterThan(140);
    expectReference(mesh);
  });

  it('reuses the slots of groups that were removed, without building a new tree', () => {
    const next = random(22);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    mesh.removeInstances(...Array.from({ length: 120 }, (_value, id) => id));
    for (let step = 0; step < 6; step++) {
      mesh.addInstances(100, (entity) => entity.position.set(step * 5 + next() * 5, 0, next() * 5));
      select(mesh);
      select(mesh);
      expect(index.slots.looseCount).toBe(0);
      expect(index.slots.treeSlots).toBeLessThanOrEqual(1000 + 250);
      expectReference(mesh);
      const first = index.slots.ids[1000];
      if (step < 5) mesh.removeInstances(...Array.from({ length: 1000 }, (_value, id) => id).filter((id) => id !== first && index.slots.ids.indexOf(id) >= 1000));
    }
  });

  it('lets leaves stay in the tree when there is no loose slot left', () => {
    const next = random(10);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    select(mesh);
    for (let id = 0; id < 1000; id++) translate(mesh, id, 500 * (1 + (id % 7)), 0);
    mesh.bvh?.getBoxAt(0, new Box3());
    expect(index.slots.nodes.depth).toBe(0);
    expectReference(mesh);
  });

  it('takes insertions without selections in between, and repeated ones', () => {
    const next = random(14);
    const mesh = new InstancedMesh2(new BoxGeometry(), new MeshBasicMaterial(), { capacity: 40 });
    meshes.push(mesh);
    mesh.computeBVH();
    mesh.addInstances(900, (entity) => entity.position.set((next() - 0.5) * 80, 0, (next() - 0.5) * 80));
    mesh.setVisibilityAt(899, false);
    mesh.removeInstances(500, 898);
    expectReference(mesh);
    expect(slotsOf(mesh).nodes.depth).toBeGreaterThan(0);
    mesh.bvh?.insertRange([1, 2, 899]);
    expectReference(mesh);
    mesh.clearInstances();
    expectReference(mesh);
    mesh.addInstances(100, (entity) => entity.position.set((next() - 0.5) * 80, 0, (next() - 0.5) * 80));
    expectReference(mesh);
  });

  it('keeps pending leaves removable, hideable and movable before the next build', () => {
    const mesh = create(100, random(15));
    mesh.resizeCapacity(300);
    mesh.setVisibilityAt(7, false);
    mesh.removeInstances(8);
    translate(mesh, 9, 5, 5);
    expect([mesh.bvh?.has(7), mesh.bvh?.has(8)]).toEqual([true, false]);
    expectReference(mesh);
  });

  it('takes more insertions than loose slots after as many removals', () => {
    const next = random(17);
    const mesh = create(1000, next);
    mesh.removeInstances(...Array.from({ length: 600 }, (_value, id) => id));
    mesh.addInstances(600, (entity) => entity.position.set((next() - 0.5) * 90, 0, (next() - 0.5) * 90));
    mesh.setVisibilityAt(0, false);
    mesh.setVisibilityAt(599, false);
    mesh.removeInstances(1, 598);
    expectReference(mesh);
  });

  it('visits only the leaves without a tree, and nothing without leaves', () => {
    const mesh = create(10, random(18));
    const count = (): number => {
      let boxes = 0;
      mesh.bvh?.visitBoxes(0, () => boxes++);
      return boxes;
    };
    expect(count()).toBe(10);
    mesh.clearInstances();
    expect(count()).toBe(0);
  });

  it('shows hidden instances again, also those inserted hidden', () => {
    const mesh = create(300, random(19));
    for (const id of [5, 6, 7]) mesh.setVisibilityAt(id, false);
    expectReference(mesh);
    bvhOf(mesh).delete(5);
    bvhOf(mesh).insert(5);
    expectReference(mesh);
    for (const id of [5, 6]) mesh.setVisibilityAt(id, true);
    expectReference(mesh);
    expect(slotsOf(mesh).unseenCount).toBe(2);
  });

  it('drops the changes of removed instances', () => {
    const mesh = create(300, random(16));
    select(mesh);
    translate(mesh, 10, 1, 1);
    mesh.removeInstances(10);
    mesh.bvh?.move(10);
    expectReference(mesh);
  });
});

describe('BoxIndex under random changes', () => {
  /** Random changes as applications make them, each followed by a comparison with a test of every instance. */
  function* changeAtRandom(mesh: InstancedMesh2, next: () => number, steps: number): Generator<string> {
    const pick = (): number => Math.floor(next() * mesh._instanceIdEnd);
    const place = (id: number, x: number, z: number): void => {
      if (!mesh.getActiveAt(id)) return;
      mesh.setMatrixAt(id, new Matrix4().makeRotationY(next() * 6).setPosition(x, (next() - 0.5) * 10, z));
    };
    const changes: Record<string, () => void> = {
      'moves a group': () => {
        const start = pick(), count = 20 + Math.floor(next() * 150), x = (next() - 0.5) * 120, z = (next() - 0.5) * 120;
        for (let id = start; id < Math.min(start + count, mesh._instanceIdEnd); id++) place(id, x + next() * 12, z + next() * 12);
      },
      'moves single instances': () => {
        for (let i = 0, count = 1 + Math.floor(next() * 40); i < count; i++) place(pick(), (next() - 0.5) * 100, (next() - 0.5) * 100);
      },
      'moves everything a little': () => {
        for (let id = 0; id < mesh._instanceIdEnd; id++) if (mesh.getActiveAt(id)) translate(mesh, id, next() * 0.2, next() * 0.2);
      },
      'removes instances': () => {
        for (let i = 0, count = Math.floor(next() * 60); i < count; i++) mesh.removeInstances(pick());
      },
      'removes a group': () => {
        const start = pick();
        for (let id = start; id < Math.min(start + 50, mesh._instanceIdEnd); id++) mesh.removeInstances(id);
      },
      'adds instances': () => {
        const x = (next() - 0.5) * 60;
        mesh.addInstances(Math.floor(next() * 80), (entity) => entity.position.set(x + next() * 20, next() * 5, (next() - 0.5) * 60));
      },
      'hides and shows instances': () => {
        for (let i = 0, count = Math.floor(next() * 80); i < count; i++) mesh.setVisibilityAt(pick(), next() < 0.5);
      },
      'hides or shows a group': () => {
        const start = pick(), visible = next() < 0.5;
        for (let id = start; id < Math.min(start + 100, mesh._instanceIdEnd); id++) mesh.setVisibilityAt(id, visible);
      },
      resizes: () => {
        if (next() < 0.2) mesh.resizeCapacity(Math.max(mesh._instanceIdEnd, 600 + Math.floor(next() * 600)));
      },
      'stays calm': () => {
        for (let pass = 0; pass < 40; pass++) select(mesh);
      }
    };
    const names = Object.keys(changes);
    for (let step = 0; step < steps; step++) {
      const name = names[Math.floor(next() * names.length)];
      changes[name]();
      yield `step ${step} ${name}`;
    }
  }

  it.each([1, 2, 3, 4])('selects and queries like a test of every box (seed %s)', (seed) => {
    const next = random(seed);
    const mesh = create(800, next);
    for (const _step of changeAtRandom(mesh, next, 60)) expectReference(mesh);
  });

  it.each([5, 6, 7, 8])('selects the level of every distance (seed %s)', (seed) => {
    const next = random(seed);
    const mesh = create(800, next);
    mesh.addLOD(new BoxGeometry(), new MeshBasicMaterial(), 20);
    mesh.addLOD(new BoxGeometry(), new MeshBasicMaterial(), 45);
    for (const _step of changeAtRandom(mesh, next, 60)) {
      expectReference(mesh);
      expectLevels(mesh, [0, 20, 45]);
    }
  });
});

describe('box node layout', () => {
  it('interleaves the bits of Morton codes and addresses slots by node', () => {
    expect([getMortonCode(1, 0, 0), getMortonCode(0, 1, 0), getMortonCode(0, 0, 1), getMortonCode(3, 0, 2)]).toEqual([1, 2, 4, 41]);
    expect(getMortonCode(1023, 1023, 1023)).toBe(2 ** 30 - 1);
    expect([getBoxOffset(7), getBoxOffset(8), getBoxOffset(17)]).toEqual([7, 48, 97]);
  });
});

describe('writeFrustumPlanes', () => {
  it.each([
    [WebGLCoordinateSystem, false], [WebGPUCoordinateSystem, false], [WebGPUCoordinateSystem, true]
  ])('writes the planes of Frustum.setFromProjectionMatrix (%s, reversed depth %s)', (coordinateSystem, reversedDepth) => {
    const view = new PerspectiveCamera(60, 1.3, 0.1, 200);
    view.coordinateSystem = coordinateSystem;
    (view as unknown as { _reversedDepth: boolean })._reversedDepth = reversedDepth;
    view.position.set(3, -4, 5);
    view.lookAt(0, 1, 0);
    view.updateProjectionMatrix();
    view.updateMatrixWorld(true);
    const matrix = new Matrix4().multiplyMatrices(view.projectionMatrix, view.matrixWorldInverse);
    const planes = new Float64Array(frustumPlanesSize);

    writeFrustumPlanes(matrix.elements, coordinateSystem === WebGPUCoordinateSystem || reversedDepth, planes);

    const expected = new Frustum().setFromProjectionMatrix(matrix, coordinateSystem, reversedDepth).planes;
    const sorted = (rows: number[][]): string[] => rows.map((row) => row.map((value) => value.toFixed(6)).join()).sort();
    const written = Array.from({ length: 6 }, (_value, i) => Array.from(planes.subarray(i * 4, i * 4 + 4)));
    expect(sorted(written)).toEqual(sorted(expected.map((plane) => [...plane.normal.toArray(), plane.constant])));
  });

  it('writes a plane at infinity as zeros, which accept every point', () => {
    const planes = new Float64Array(frustumPlanesSize).fill(NaN);
    writeFrustumPlanes(new Matrix4().set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0).elements, true, planes);
    expect(planes.every((value) => !Number.isNaN(value))).toBe(true);
    expect(Array.from(planes.subarray(20))).toEqual([0, 0, 0, 0]);
  });
});
