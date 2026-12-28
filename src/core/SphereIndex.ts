import type { Sphere } from 'three';
import { ChangeList } from './ChangeList.js';

/** Bounding spheres of the instances in flat arrays, for culling without a BVH. Unavailable instances have a radius of `-Infinity`. */
export class SphereIndex {
  public readonly x: Float64Array;
  public readonly y: Float64Array;
  public readonly z: Float64Array;
  public readonly radius: Float64Array;
  private readonly _changes: ChangeList;
  /** IDs below it were available for the last refresh. */
  private _end = 0;
  private _isStale = true;
  private _centerX = 0;
  private _centerY = 0;
  private _centerZ = 0;
  private _sphereRadius = 0;

  public constructor(capacity: number) {
    this.x = new Float64Array(capacity);
    this.y = new Float64Array(capacity);
    this.z = new Float64Array(capacity);
    this.radius = new Float64Array(capacity);
    this._changes = new ChangeList(capacity);
  }

  /** Records a change of the matrix or the availability of an ID. */
  public mark(id: number): void {
    this._changes.mark(id);
  }

  /** Applies the recorded changes to the spheres of the IDs below `end`: `sphere` under each matrix. */
  public refresh(matrices: Float32Array, availability: boolean[], end: number, sphere: Sphere): void {
    const changes = this._changes;

    this.readSphere(sphere);
    this.markNewIds(end);

    if (this._isStale || changes.count > end >> 2) {
      this.updateAll(matrices, availability, end);
    } else if (changes.count > 0) {
      this.updateChanged(matrices, availability);
    }

    this._isStale = false;
    changes.clear();
  }

  /**
   * Writes the IDs below `end` whose spheres intersect the frustum, in ascending order. Without early exits: the plane that rejects a sphere
   * is unpredictable, and mispredicted branches cost more than the tests.
   * @returns Their count.
   */
  // eslint-disable-next-line max-lines-per-function -- hot path: one pass over the spheres with the planes in locals
  public select(planes: Float64Array, end: number, target: Uint32Array): number {
    const xs = this.x, ys = this.y, zs = this.z, radii = this.radius;
    const ax = planes[0], ay = planes[1], az = planes[2], aw = planes[3];
    const bx = planes[4], by = planes[5], bz = planes[6], bw = planes[7];
    const cx = planes[8], cy = planes[9], cz = planes[10], cw = planes[11];
    const dx = planes[12], dy = planes[13], dz = planes[14], dw = planes[15];
    const ex = planes[16], ey = planes[17], ez = planes[18], ew = planes[19];
    const fx = planes[20], fy = planes[21], fz = planes[22], fw = planes[23];
    let count = 0;

    for (let id = 0; id < end; id++) {
      const x = xs[id], y = ys[id], z = zs[id], limit = -radii[id];

      target[count] = id;
      count += (+(ax * x + ay * y + az * z + aw >= limit))
        & (+(bx * x + by * y + bz * z + bw >= limit))
        & (+(cx * x + cy * y + cz * z + cw >= limit))
        & (+(dx * x + dy * y + dz * z + dw >= limit))
        & (+(ex * x + ey * y + ez * z + ew >= limit))
        & (+(fx * x + fy * y + fz * z + fw >= limit));
    }

    return count;
  }

  private readSphere(sphere: Sphere): void {
    const center = sphere.center;
    const isSame = center.x === this._centerX && center.y === this._centerY && center.z === this._centerZ && sphere.radius === this._sphereRadius;

    if (isSame) return;

    this._centerX = center.x;
    this._centerY = center.y;
    this._centerZ = center.z;
    this._sphereRadius = sphere.radius;
    this._isStale = true;
  }

  private markNewIds(end: number): void {
    const changes = this._changes;

    for (let id = this._end; id < end; id++) {
      changes.mark(id);
    }

    this._end = end;
  }

  /** The largest scale is found without `Math.max`, which takes twice as long here. */
  // eslint-disable-next-line max-lines-per-function -- hot path: runs per frame when every instance moves, with the matrix in locals
  private updateAll(matrices: Float32Array, availability: boolean[], end: number): void {
    const xs = this.x, ys = this.y, zs = this.z, radii = this.radius;
    const cx = this._centerX, cy = this._centerY, cz = this._centerZ, sphereRadius = this._sphereRadius;

    for (let id = 0, offset = 0; id < end; id++, offset += 12) {
      const m0 = matrices[offset], m4 = matrices[offset + 1], m8 = matrices[offset + 2];
      const m1 = matrices[offset + 4], m5 = matrices[offset + 5], m9 = matrices[offset + 6];
      const m2 = matrices[offset + 8], m6 = matrices[offset + 9], m10 = matrices[offset + 10];
      const scaleXSq = m0 * m0 + m1 * m1 + m2 * m2;
      const scaleYSq = m4 * m4 + m5 * m5 + m6 * m6;
      const scaleZSq = m8 * m8 + m9 * m9 + m10 * m10;
      const scaleXYSq = (scaleXSq + scaleYSq + Math.abs(scaleXSq - scaleYSq)) * 0.5;

      xs[id] = m0 * cx + m4 * cy + m8 * cz + matrices[offset + 3];
      ys[id] = m1 * cx + m5 * cy + m9 * cz + matrices[offset + 7];
      zs[id] = m2 * cx + m6 * cy + m10 * cz + matrices[offset + 11];
      radii[id] = sphereRadius * Math.sqrt((scaleXYSq + scaleZSq + Math.abs(scaleXYSq - scaleZSq)) * 0.5);
    }

    for (let id = 0; id < end; id++) {
      if (availability[id * 2] && availability[id * 2 + 1]) continue;
      radii[id] = -Infinity;
    }
  }

  // eslint-disable-next-line max-lines-per-function -- hot path: runs per moved instance and frame, with the matrix in locals
  private updateChanged(matrices: Float32Array, availability: boolean[]): void {
    const xs = this.x, ys = this.y, zs = this.z, radii = this.radius;
    const cx = this._centerX, cy = this._centerY, cz = this._centerZ, sphereRadius = this._sphereRadius;
    const changes = this._changes;
    const ids = changes.ids;

    for (let i = 0, l = changes.count; i < l; i++) {
      const id = ids[i];

      if (!availability[id * 2] || !availability[id * 2 + 1]) {
        radii[id] = -Infinity;
        continue;
      }

      const offset = id * 12;
      const m0 = matrices[offset], m4 = matrices[offset + 1], m8 = matrices[offset + 2];
      const m1 = matrices[offset + 4], m5 = matrices[offset + 5], m9 = matrices[offset + 6];
      const m2 = matrices[offset + 8], m6 = matrices[offset + 9], m10 = matrices[offset + 10];

      xs[id] = m0 * cx + m4 * cy + m8 * cz + matrices[offset + 3];
      ys[id] = m1 * cx + m5 * cy + m9 * cz + matrices[offset + 7];
      zs[id] = m2 * cx + m6 * cy + m10 * cz + matrices[offset + 11];
      radii[id] = sphereRadius * Math.sqrt(Math.max(m0 * m0 + m1 * m1 + m2 * m2, m4 * m4 + m5 * m5 + m6 * m6, m8 * m8 + m9 * m9 + m10 * m10));
    }
  }
}
