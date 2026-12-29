import { getMortonCode } from './boxNodes.js';
import { radixSort, sortDepthBits, sortIds } from './radixSort.js';

/** Writes the first `count` IDs of `sortIds` into `target` along a Morton curve; one scale for every axis keeps its cells cubic. */
// eslint-disable-next-line max-lines-per-function -- hot path: runs per instance in builds, with the bounds in locals
export function sortByPosition(matrices: Float32Array, count: number, target: Uint32Array): void {
  const ids = sortIds;
  const codes = sortDepthBits;
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const offset = ids[i] * 12;
    const x = matrices[offset + 3], y = matrices[offset + 7], z = matrices[offset + 11];

    minX = x < minX ? x : minX;
    minY = y < minY ? y : minY;
    minZ = z < minZ ? z : minZ;
    maxX = x > maxX ? x : maxX;
    maxY = y > maxY ? y : maxY;
    maxZ = z > maxZ ? z : maxZ;
  }

  const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
  const scale = extent > 0 ? 1023 / extent : 0;

  for (let i = 0; i < count; i++) {
    const offset = ids[i] * 12;

    codes[i] = getMortonCode((matrices[offset + 3] - minX) * scale, (matrices[offset + 7] - minY) * scale, (matrices[offset + 11] - minZ) * scale);
  }

  radixSort(target, count, false);
}
