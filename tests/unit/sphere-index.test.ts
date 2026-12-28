import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { BoxGeometry, Euler, Frustum, Matrix4, MeshBasicMaterial, PerspectiveCamera, Quaternion, Sphere, Vector3 } from 'three';
import { InstancedMesh2 } from '../../src/index.js';
import { ChangeList } from '../../src/core/ChangeList.js';
import { uninstallInstancedRenderer } from '../../src/install/Installation.js';
import { prepareBufferContext } from '../helpers/prepareBufferContext.js';

function random(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

describe('ChangeList', () => {
  it('lists each ID once until it is cleared', () => {
    const changes = new ChangeList(100);
    for (const id of [7, 3, 7, 99, 3]) changes.mark(id);
    expect(Array.from(changes.ids.subarray(0, changes.count))).toEqual([7, 3, 99]);
    expect([changes.flags[7], changes.flags[8]]).toEqual([1, 0]);

    changes.clear();
    expect(changes.count).toBe(0);
    expect(changes.flags.every((flag) => flag === 0)).toBe(true);

    for (let id = 0; id < 100; id++) changes.mark(id);
    changes.clear();
    expect(changes.flags.every((flag) => flag === 0)).toBe(true);
    changes.mark(3);
    expect(Array.from(changes.ids.subarray(0, changes.count))).toEqual([3]);
  });
});

describe('linear selection', () => {
  const meshes: InstancedMesh2[] = [];
  beforeEach(prepareBufferContext);
  afterEach(() => {
    for (const mesh of meshes) {
      mesh.dispose();
      mesh.geometry.dispose();
      (mesh.material as MeshBasicMaterial).dispose();
    }
    meshes.length = 0;
    vi.restoreAllMocks();
    uninstallInstancedRenderer();
  });

  function create(capacity: number): InstancedMesh2 {
    const mesh = new InstancedMesh2(new BoxGeometry(0.4, 0.6, 0.8).translate(0.3, -0.2, 0.1), new MeshBasicMaterial(), { capacity });
    meshes.push(mesh);
    return mesh;
  }

  const camera = new PerspectiveCamera(50, 1.5, 0.5, 40);
  camera.position.set(2, 1, 12);
  camera.lookAt(0, 0, 0);
  camera.updateMatrixWorld(true);

  function place(next: () => number): Matrix4 {
    return new Matrix4().compose(
      new Vector3((next() - 0.5) * 40, (next() - 0.5) * 40, (next() - 0.5) * 40),
      new Quaternion().setFromEuler(new Euler(next() * 6, next() * 6, next() * 6)),
      new Vector3(next() * 2 - 1, next() + 0.2, -next())
    );
  }

  /** The selection equals the three.js test of every sphere, in ascending order. */
  function expectReference(mesh: InstancedMesh2): void {
    mesh.updateMatrixWorld(true);
    const frustum = new Frustum().setFromProjectionMatrix(
      new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(mesh.matrixWorld)
    );
    const expected: number[] = [];
    for (let id = 0; id < mesh._instanceIdEnd; id++) {
      if (!mesh.getActiveAndVisibilityAt(id)) continue;
      const sphere = new Sphere().copy(mesh.getCullingSphere()).applyMatrix4(mesh.getMatrixAt(id, new Matrix4()));
      if (frustum.intersectsSphere(sphere)) expected.push(id);
    }
    mesh.performFrustumCulling(camera);
    expect(Array.from(mesh._indexBuffer.array.subarray(0, mesh.count))).toEqual(expected);
  }

  it('follows few and many moves, visibility, removal, reuse and growth', () => {
    const next = random(11);
    const mesh = create(400);
    mesh.addInstances(300);
    for (let id = 0; id < 300; id++) mesh.setMatrixAt(id, place(next));
    expectReference(mesh);
    expect(mesh.count).toBeGreaterThan(10);
    for (const moved of [0, 1, 20, 300]) {
      for (let i = 0; i < moved; i++) mesh.setMatrixAt(i, place(next));
      mesh.setVisibilityAt(moved % 300, false);
      mesh.setVisibilityAt((moved + 7) % 300, false);
      expectReference(mesh);
      mesh.setVisibilityAt((moved + 7) % 300, true);
      expectReference(mesh);
    }
    mesh.removeInstances(4, 5, 298, 299);
    expectReference(mesh);
    mesh.addInstances(3, (entity) => entity.position.set(0, 0, 0));
    expectReference(mesh);
    mesh.addInstances(200, (entity) => entity.position.set((next() - 0.5) * 20, 0, 0));
    expectReference(mesh);
    mesh.clearInstances();
    expectReference(mesh);
    mesh.addInstances(5);
    expectReference(mesh);
    expect(mesh.count).toBe(5);
  });

  it('reads replaced bounds', () => {
    const next = random(12);
    const mesh = create(100);
    mesh.addInstances(100);
    for (let id = 0; id < 100; id++) mesh.setMatrixAt(id, place(next));
    expectReference(mesh);
    const previous = mesh.count;
    mesh.geometry.boundingSphere = new Sphere(new Vector3(0, 0, 0), 8);
    expectReference(mesh);
    expect(mesh.count).toBeGreaterThan(previous);
    for (const center of [new Vector3(1, 0, 0), new Vector3(1, 2, 0), new Vector3(1, 2, 3)]) {
      mesh.geometry.boundingSphere = new Sphere(center, 8);
      expectReference(mesh);
    }
  });

  it('follows the changes made while a BVH selected the instances', () => {
    const next = random(13);
    const mesh = create(100);
    mesh.addInstances(100);
    expectReference(mesh);
    mesh.computeBVH();
    mesh.updateMatrixWorld(true);
    mesh.performFrustumCulling(camera);
    expect(mesh._spheres).toBeNull();
    for (let id = 0; id < 50; id++) mesh.setMatrixAt(id, place(next));
    mesh.disposeBVH();
    expectReference(mesh);
  });
});
