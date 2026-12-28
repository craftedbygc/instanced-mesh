import type { Camera } from 'three';
import { Matrix4, WebGPUCoordinateSystem } from 'three';
import type { InstancedBVH } from '../core/InstancedBVH.js';
import { InstancedMesh2 } from '../core/InstancedMesh2.js';
import type { LODInfoData, LODList } from '../core/LODInfo.js';
import { SphereIndex } from '../core/SphereIndex.js';
import { frustumPlanesSize, writeFrustumPlanes } from '../utils/frustumPlanes.js';
import { getGeometryBoundingSphere } from '../utils/getGeometryBounds.js';
import './LOD.js';
import './Skinning.js';

/**
 * Called for each instance in the frustum; returning `false` skips it.
 * @param cameraLOD Camera the LOD levels are measured from, provided when the LOD list of the pass has levels.
 * @param LODIndex Level of the instance, provided with `cameraLOD`.
 */
export type OnFrustumEnterCallback = (index: number, camera: Camera, cameraLOD?: Camera, LODIndex?: number) => boolean;

declare module '../core/InstancedMesh2.js' {
  interface InstancedMesh2 {
    /**
     * Selects the instances drawn by the next draws: frustum culling with `camera`, LOD levels measured from `cameraLOD`.
     * @param cameraLOD The main camera in shadow passes.
     */
    performFrustumCulling(camera: Camera, cameraLOD?: Camera): void;

    /** @internal */ frustumCulling(camera: Camera): void;
    /** @internal */ BVHCulling(camera: Camera, bvh: InstancedBVH): void;
    /** @internal */ linearCulling(camera: Camera): void;
    /** @internal */ frustumCullingLOD(info: LODInfoData, camera: Camera, cameraLOD: Camera): void;
  }
}

const _projScreenMatrix = new Matrix4();
const _planes = new Float64Array(frustumPlanesSize);

InstancedMesh2.prototype.performFrustumCulling = function (this: InstancedMesh2, camera, cameraLOD = camera) {
  const owner = this._lodOwner;
  if (owner !== null) {
    owner.performFrustumCulling(camera, cameraLOD);
    return;
  }

  const info = this._LODInfo;
  if (info !== null) {
    this.frustumCullingLOD(info, camera, cameraLOD);
    return;
  }

  if (this._instanceIdEnd === 0) {
    this.count = 0;
    return;
  }

  this.frustumCulling(camera);
};

InstancedMesh2.prototype.frustumCulling = function (this: InstancedMesh2, camera) {
  if (!this._perObjectFrustumCulled) {
    this.count = selectAvailable(this._availabilityArray, this._instanceIdEnd, this._indexBuffer.array);
    this._indexBuffer.version++;
    return;
  }
  updateProjScreenMatrix(this, camera);

  const bvh = this._bvh;
  if (bvh !== null) {
    this.BVHCulling(camera, bvh);
    return;
  }
  this.linearCulling(camera);
};

InstancedMesh2.prototype.BVHCulling = function (this: InstancedMesh2, camera, bvh) {
  const array = this._indexBuffer.array;
  const count = selectBVH(this, camera, bvh, array);

  this.count = filterEntered(array, count, camera, this.onFrustumEnter);
  this._indexBuffer.version++;
};

InstancedMesh2.prototype.linearCulling = function (this: InstancedMesh2, camera) {
  const array = this._indexBuffer.array;
  const count = selectLinear(this, this._availabilityArray, camera, array);

  this.count = filterEntered(array, count, camera, this.onFrustumEnter);
  this._indexBuffer.version++;
};

InstancedMesh2.prototype.frustumCullingLOD = function (this: InstancedMesh2, info, camera, cameraLOD) {
  const list = info.getPassList(camera, cameraLOD);

  clearLODCounts(info, list);
  if (this._instanceIdEnd === 0) return;

  if (list === null) {
    this.frustumCulling(camera);
    return;
  }

  this.beginLODLevels(list, cameraLOD);
  const candidates = list.levels[0].object._indexBuffer.array;
  const availability = this._availabilityArray;

  if (!this._perObjectFrustumCulled) {
    this.appendLODLevels(list, camera, cameraLOD, candidates, 0, selectAvailable(availability, this._instanceIdEnd, candidates));
  } else {
    updateProjScreenMatrix(this, camera);
    const bvh = this._bvh;
    if (bvh === null) {
      this.appendLODLevels(list, camera, cameraLOD, candidates, 0, selectLinear(this, availability, camera, candidates));
    } else {
      const center = getGeometryBoundingSphere(this.geometry).center;
      const start = this.useDistanceForLOD && !list.hasHysteresis && bvh.boundsContain(center.x, center.y, center.z)
        ? selectBVHLevels(this, list, camera, cameraLOD, bvh)
        : -1;
      if (start >= 0) {
        this.appendLODLevels(list, camera, cameraLOD, candidates, start, candidates.length - start);
      } else {
        this.appendLODLevels(list, camera, cameraLOD, candidates, 0, selectBVH(this, camera, bvh, candidates));
      }
    }
  }

  this.endLODLevels(list);
};

function updateProjScreenMatrix(mesh: InstancedMesh2, camera: Camera): void {
  _projScreenMatrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(mesh.matrixWorld);
}

function clearLODCounts(info: LODInfoData, list: LODList | null): void {
  const objects = info.objects;

  for (let i = 0, l = objects.length; i < l; i++) {
    objects[i].count = 0;
  }

  if (list === null) return;

  const levels = list.levels;

  for (let i = 0, l = levels.length; i < l; i++) {
    levels[i].object._indexBuffer.version++;
  }
}

function selectAvailable(availability: boolean[], end: number, array: Uint32Array): number {
  let count = 0;
  for (let i = 0; i < end; i++) {
    if (availability[i * 2] && availability[i * 2 + 1]) {
      array[count++] = i;
    }
  }
  return count;
}

function selectBVH(mesh: InstancedMesh2, camera: Camera, bvh: InstancedBVH, target: Uint32Array): number {
  mesh._spheres = null;
  return bvh.select(_projScreenMatrix, camera.coordinateSystem, camera.reversedDepth, target);
}

/**
 * Selects the levels the BVH proves into the arrays of `list`.
 * @returns Start, in the first array, of the selected IDs without a level, or -1 when the BVH cannot select levels.
 */
function selectBVHLevels(mesh: InstancedMesh2, list: LODList, camera: Camera, cameraLOD: Camera, bvh: InstancedBVH): number {
  const start = bvh.selectLevels(
    _projScreenMatrix, mesh.matrixWorld, cameraLOD.matrixWorld, list, camera.coordinateSystem, camera.reversedDepth
  );
  const onFrustumEnter = mesh.onFrustumEnter;

  mesh._spheres = null;

  if (start < 0 || onFrustumEnter === null) return start;

  for (let level = 0, l = list.levels.length; level < l; level++) {
    list.counts[level] = filterEnteredLevel(list.arrays[level], list.counts[level], camera, cameraLOD, level, onFrustumEnter);
  }

  return start;
}

function selectLinear(mesh: InstancedMesh2, availability: boolean[], camera: Camera, target: Uint32Array): number {
  const end = mesh._instanceIdEnd;
  const spheres = mesh._spheres ??= new SphereIndex(mesh._capacity);

  spheres.refresh(mesh._matrixBuffer.array, availability, end, mesh.getCullingSphere());
  writeFrustumPlanes(_projScreenMatrix.elements, camera.reversedDepth || camera.coordinateSystem === WebGPUCoordinateSystem, _planes);
  return spheres.select(_planes, end, target);
}

function filterEntered(array: Uint32Array, count: number, camera: Camera, onFrustumEnter: OnFrustumEnterCallback | null): number {
  if (onFrustumEnter === null) return count;

  let entered = 0;

  for (let i = 0; i < count; i++) {
    const id = array[i];

    if (onFrustumEnter(id, camera)) {
      array[entered++] = id;
    }
  }

  return entered;
}

function filterEnteredLevel(
  array: Uint32Array, count: number, camera: Camera, cameraLOD: Camera, level: number, onFrustumEnter: OnFrustumEnterCallback
): number {
  let entered = 0;

  for (let i = 0; i < count; i++) {
    const id = array[i];

    if (onFrustumEnter(id, camera, cameraLOD, level)) {
      array[entered++] = id;
    }
  }

  return entered;
}
