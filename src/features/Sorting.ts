import type { Camera, Sphere } from 'three';
import { InstancedMesh2 } from '../core/InstancedMesh2.js';
import { getGeometryBoundingSphere } from '../utils/getGeometryBounds.js';
import { prepareRadixSort, radixSort, sortDepths, sortIds } from '../utils/radixSort.js';
import './Skinning.js';

declare module '../core/InstancedMesh2.js' {
  interface InstancedMesh2 {
    /** @internal Sorts the drawn prefix by view depth from `camera`; draws of the other direction consume it reversed. */
    sortInstances(camera: Camera, descending: boolean): void;
  }
}

InstancedMesh2.prototype.sortInstances = function (this: InstancedMesh2, camera, descending) {
  const buffer = this._indexBuffer;
  if (this._sortedIndexVersion === buffer.version) return;
  const count = this.count;
  if (count > 1) {
    const owner = this._instanceOwner;
    prepareRadixSort(count);
    writeDepths(owner, camera, owner._skinBounds !== null ? owner.getSkinCullingSphere() : getGeometryBoundingSphere(owner.geometry), buffer.array, count);
    radixSort(buffer.array, count, descending);
    buffer.version++;
  }
  buffer.reversed = descending;
  this._sortedIndexVersion = buffer.version;
};

function writeDepths(mesh: InstancedMesh2, camera: Camera, sphere: Sphere, array: Uint32Array, count: number): void {
  const matrices = mesh._matrixBuffer.array;
  const view = camera.matrixWorld.elements;
  const forwardLength = Math.sqrt(view[8] * view[8] + view[9] * view[9] + view[10] * view[10]);
  const fx = -view[8] / forwardLength, fy = -view[9] / forwardLength, fz = -view[10] / forwardLength;
  const world = mesh.matrixWorld.elements;
  const ax = world[0] * fx + world[1] * fy + world[2] * fz;
  const ay = world[4] * fx + world[5] * fy + world[6] * fz;
  const az = world[8] * fx + world[9] * fy + world[10] * fz;
  const b = (world[12] - view[12]) * fx + (world[13] - view[13]) * fy + (world[14] - view[14]) * fz;
  const center = sphere.center;
  const cx = center.x, cy = center.y, cz = center.z;
  const centered = cx === 0 && cy === 0 && cz === 0;
  const depths = sortDepths;
  const ids = sortIds;

  for (let i = 0; i < count; i++) {
    const id = array[i];
    const offset = id * 12;
    let x = matrices[offset + 3];
    let y = matrices[offset + 7];
    let z = matrices[offset + 11];
    if (!centered) {
      x += matrices[offset] * cx + matrices[offset + 1] * cy + matrices[offset + 2] * cz;
      y += matrices[offset + 4] * cx + matrices[offset + 5] * cy + matrices[offset + 6] * cz;
      z += matrices[offset + 8] * cx + matrices[offset + 9] * cy + matrices[offset + 10] * cz;
    }
    const depth = ax * x + ay * y + az * z + b;
    depths[i] = depth === 0 ? 0 : depth;
    ids[i] = id;
  }
}
