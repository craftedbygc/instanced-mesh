import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Box3, BoxGeometry, Frustum, Matrix4, MeshBasicMaterial, OrthographicCamera, PerspectiveCamera, Ray, Raycaster, Vector3, WebGLCoordinateSystem, WebGPUCoordinateSystem } from 'three';
import type { Camera } from 'three';
import { InstancedMesh2 } from '../../src/index.js';
import type { BVHParams } from '../../src/index.js';
import type { BoxIndex } from '../../src/core/BoxIndex.js';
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
  return Array.from(mesh._indexBuffer.array.subarray(0, mesh.count)).sort((a, b) => a - b);
}

/** Every slot, node box and lookup agrees with the instances. */
function expectConsistent(mesh: InstancedMesh2): void {
  const index = indexOf(mesh);
  const { ids, states, treeSlots, looseCount } = index;
  const levels = index.nodes.levels;
  const listed: number[] = [];
  let unseen = 0;
  for (let slot = 0; slot < treeSlots + looseCount; slot++) {
    const state = states[slot];
    if (slot < index.treeSize && state !== 3) unseen++;
    if (state === 0) {
      expect(slot).toBeLessThan(treeSlots);
      expect(readBox(levels[0], slot, new Box3())).toBe(false);
      continue;
    }
    listed.push(ids[slot]);
    expect(state).toBe(mesh.getVisibilityAt(ids[slot]) ? 3 : 2);
  }
  const active: number[] = [];
  for (let id = 0; id < mesh._instanceIdEnd; id++) if (mesh.getActiveAt(id)) active.push(id);
  expect(listed.sort((a, b) => a - b)).toEqual(active);
  expect(index.size).toBe(active.length);
  expect(index.unseenCount).toBe(unseen);
  for (let level = 0, slots = treeSlots; level < index.nodes.depth - 1; level++, slots = Math.ceil(slots / 8)) {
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
    expect(indexOf(mesh).nodes.depth).toBe(4);
    expect(indexOf(mesh).looseCount).toBe(0);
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
    expect(indexOf(mesh).nodes.depth).toBe(0);
    expect(indexOf(mesh).looseCount).toBe(64);
    expectReference(mesh);
    mesh.removeInstances(0, 63, 20);
    expectReference(mesh);
  });

  it('builds trees of instances at one position', () => {
    const mesh = new InstancedMesh2(new BoxGeometry(), new MeshBasicMaterial(), { capacity: 100 });
    meshes.push(mesh);
    mesh.addInstances(100);
    mesh.computeBVH();
    expect(indexOf(mesh).nodes.depth).toBeGreaterThan(0);
    expectReference(mesh);
  });

  it.each([0, 1])('follows few and many small moves (margin %s)', (margin) => {
    const next = random(5);
    const mesh = create(1000, next, { margin });
    for (const moved of [5, 40, 1000, 3]) {
      for (let i = 0; i < moved; i++) translate(mesh, i, (next() - 0.5) * 0.3, (next() - 0.5) * 0.3);
      expectReference(mesh);
    }
    expect(indexOf(mesh).nodes.depth).toBeGreaterThan(0);
  });

  it('keeps node boxes unchanged by moves inside the margin', () => {
    const mesh = create(200, random(6), { margin: 1 });
    select(mesh);
    const nodes = indexOf(mesh).nodes;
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
    const looseCount = indexOf(mesh).looseCount;
    expect(looseCount).toBeGreaterThan(10);
    for (let id = 0; id < 1000; id++) translate(mesh, id, id > 100 && id < 130 ? 40 : 0.01, 0);
    expectReference(mesh);
    expect(indexOf(mesh).looseCount).toBeGreaterThan(looseCount);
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
    expect([index.nodes.depth, index.looseCount]).toEqual([0, 1000]);
    for (let pass = 0; pass < 40; pass++) select(mesh);
    for (let id = 0; id < 500; id++) translate(mesh, id, 1, 1);
    for (let pass = 0; pass < 60; pass++) select(mesh);
    expect(index.nodes.depth).toBe(0);
    select(mesh);
    select(mesh);
    expect(index.nodes.depth).toBeGreaterThan(0);
    expectReference(mesh);
  });

  it('builds a new tree when an old one has many loose leaves', () => {
    const next = random(9);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    for (let pass = 0; pass < 130; pass++) select(mesh);
    for (let id = 0; id < 400; id++) translate(mesh, id, (next() - 0.5) * 90, (next() - 0.5) * 90);
    select(mesh);
    expect(index.nodes.depth).toBeGreaterThan(0);
    expect(index.looseCount).toBe(0);
    expectReference(mesh);
  });

  it('lets leaves stay in the tree when there is no loose slot left', () => {
    const next = random(10);
    const mesh = create(1000, next);
    const index = indexOf(mesh);
    select(mesh);
    for (let id = 0; id < 1000; id++) translate(mesh, id, 500 * (1 + (id % 7)), 0);
    mesh.bvh?.getBoxAt(0, new Box3());
    expect(index.nodes.depth).toBe(0);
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
    expect(indexOf(mesh).nodes.depth).toBeGreaterThan(0);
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
    expect(indexOf(mesh).unseenCount).toBe(2);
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
