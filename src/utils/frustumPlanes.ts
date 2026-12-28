/** Elements of the six planes of a frustum: `nx ny nz d` each, positive inside. */
export const frustumPlanesSize = 24;

/**
 * Writes the normalized planes of the frustum of a projection matrix, as `Frustum.setFromProjectionMatrix`.
 * A plane at infinity has no direction: it is written as zeros, which accept every point.
 * @param nearAtZero Whether clip-space depth starts at 0 (WebGPU, reversed depth) instead of -1.
 */
export function writeFrustumPlanes(m: ArrayLike<number>, nearAtZero: boolean, planes: Float64Array): void {
  writePlane(planes, 0, m[3] - m[0], m[7] - m[4], m[11] - m[8], m[15] - m[12]);
  writePlane(planes, 4, m[3] + m[0], m[7] + m[4], m[11] + m[8], m[15] + m[12]);
  writePlane(planes, 8, m[3] + m[1], m[7] + m[5], m[11] + m[9], m[15] + m[13]);
  writePlane(planes, 12, m[3] - m[1], m[7] - m[5], m[11] - m[9], m[15] - m[13]);
  writePlane(planes, 16, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);

  if (nearAtZero) {
    writePlane(planes, 20, m[2], m[6], m[10], m[14]);
  } else {
    writePlane(planes, 20, m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);
  }
}

/** Moves the planes so that testing a box gives the result of the box without `margin` on every side. */
export function removeBoxMargin(planes: Float64Array, margin: number): void {
  for (let i = 0; i < frustumPlanesSize; i += 4) {
    planes[i + 3] -= margin * (Math.abs(planes[i]) + Math.abs(planes[i + 1]) + Math.abs(planes[i + 2]));
  }
}

function writePlane(planes: Float64Array, offset: number, x: number, y: number, z: number, d: number): void {
  const length = Math.sqrt(x * x + y * y + z * z);
  const inverse = length > 0 ? 1 / length : 0;

  planes[offset] = x * inverse;
  planes[offset + 1] = y * inverse;
  planes[offset + 2] = z * inverse;
  planes[offset + 3] = d * inverse;
}
