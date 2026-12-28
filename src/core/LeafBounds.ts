import type { Sphere } from 'three';
import { Box3 } from 'three';
import { getBoxOffset, nodeWidth } from '../utils/boxNodes.js';
import type { InstancedMesh2 } from './InstancedMesh2.js';

/** At least one float32 ulp, so a stored value stays outside the value computed in doubles. */
const roundingGrowth = 2 ** -23;
/** Absolute outward growth: one subnormal float32 step, which keeps values below the normal range (and zeros) conservative. */
const smallestStep = 2 ** -149;

/** What the box of every BVH leaf encloses, read from the culling bounds of the indexed mesh. */
export class LeafBounds {
  /** Builds leaves from the culling sphere when it is centered at the origin. */
  public readonly fromSphere: boolean;
  /** Expansion of every leaf box. */
  public readonly margin: number;
  /** Culling box read by the last build, copied. */
  public readonly box = new Box3();
  /** Whether leaves bound the culling sphere (`radius`) instead of the box (`center*`, `extent*`). */
  public useSphere = false;
  /** Whether the bounds are not empty: empty bounds produce no leaves. */
  public hasBounds = false;
  public centerX = 0;
  public centerY = 0;
  public centerZ = 0;
  public extentX = 0;
  public extentY = 0;
  public extentZ = 0;
  public radius = 0;

  public constructor(fromSphere: boolean, margin: number) {
    this.fromSphere = fromSphere;
    this.margin = margin;
  }

  /** Reads the bounds of `target`. */
  public read(target: InstancedMesh2): void {
    const box = this.box.copy(target.getCullingBox());

    this.readBox(box);

    const usesSphere = this.fromSphere && this.readCenteredSphere(target.getCullingSphere());

    if (usesSphere) return;

    const usesSkinSphere = this.hasBounds && target._instanceOwner._skinBounds !== null;

    if (usesSkinSphere) {
      this.readSkinSphere(target.getCullingSphere());
    }
  }

  /**
   * Writes the leaf boxes of the IDs in some slots, rounded outward: once stored as float32 they contain the boxes computed in doubles.
   * @param slots The slots at positions `start` to `end` (excluded) of this list are written, or slots `start` to `end` when `null`.
   * @param changed When not `null`, slots whose ID has no flag are skipped.
   */
  // eslint-disable-next-line max-lines-per-function -- hot path: runs per moved instance and frame, with the matrix in locals
  public writeBoxes(
    matrices: Float32Array, boxes: Float32Array, ids: Uint32Array, slots: Uint32Array | null, start: number, end: number, changed: Uint8Array | null
  ): void {
    const useSphere = this.useSphere, radius = this.radius, margin = this.margin;
    const centerX = useSphere ? 0 : this.centerX, centerY = useSphere ? 0 : this.centerY, centerZ = useSphere ? 0 : this.centerZ;
    const extentX = this.extentX, extentY = this.extentY, extentZ = this.extentZ;

    for (let i = start; i < end; i++) {
      const slot = slots === null ? i : slots[i];
      const id = ids[slot];

      if (changed !== null && changed[id] !== 1) continue;

      const offset = id * 12;
      const m0 = matrices[offset], m4 = matrices[offset + 1], m8 = matrices[offset + 2];
      const m1 = matrices[offset + 4], m5 = matrices[offset + 5], m9 = matrices[offset + 6];
      const m2 = matrices[offset + 8], m6 = matrices[offset + 9], m10 = matrices[offset + 10];
      const x = m0 * centerX + m4 * centerY + m8 * centerZ + matrices[offset + 3];
      const y = m1 * centerX + m5 * centerY + m9 * centerZ + matrices[offset + 7];
      const z = m2 * centerX + m6 * centerY + m10 * centerZ + matrices[offset + 11];
      let halfX = Math.abs(m0) * extentX + Math.abs(m4) * extentY + Math.abs(m8) * extentZ + margin;
      let halfY = Math.abs(m1) * extentX + Math.abs(m5) * extentY + Math.abs(m9) * extentZ + margin;
      let halfZ = Math.abs(m2) * extentX + Math.abs(m6) * extentY + Math.abs(m10) * extentZ + margin;

      if (useSphere) {
        const scaleSq = Math.max(m0 * m0 + m1 * m1 + m2 * m2, m4 * m4 + m5 * m5 + m6 * m6, m8 * m8 + m9 * m9 + m10 * m10);

        halfX = halfY = halfZ = radius * Math.sqrt(scaleSq) + margin;
      }

      const box = getBoxOffset(slot);

      boxes[box] = roundDown(x - halfX);
      boxes[box + nodeWidth] = roundUp(x + halfX);
      boxes[box + nodeWidth * 2] = roundDown(y - halfY);
      boxes[box + nodeWidth * 3] = roundUp(y + halfY);
      boxes[box + nodeWidth * 4] = roundDown(z - halfZ);
      boxes[box + nodeWidth * 5] = roundUp(z + halfZ);
    }
  }

  private readBox(box: Box3): void {
    const min = box.min;
    const max = box.max;

    this.centerX = (min.x + max.x) * 0.5;
    this.centerY = (min.y + max.y) * 0.5;
    this.centerZ = (min.z + max.z) * 0.5;
    this.extentX = (max.x - min.x) * 0.5;
    this.extentY = (max.y - min.y) * 0.5;
    this.extentZ = (max.z - min.z) * 0.5;
    this.useSphere = false;
    this.hasBounds = !box.isEmpty();
  }

  private readCenteredSphere(sphere: Sphere): boolean {
    const center = sphere.center;

    if (center.x !== 0 || center.y !== 0 || center.z !== 0) {
      console.warn('InstancedBVH: "getBBoxFromBSphere" is ignored because the geometry bounding sphere is not centered at the origin.');
      return false;
    }

    this.useSphere = true;
    this.hasBounds = !sphere.isEmpty();
    this.radius = sphere.radius;
    return true;
  }

  private readSkinSphere(sphere: Sphere): void {
    const center = sphere.center;
    const radius = sphere.radius;

    this.centerX = center.x;
    this.centerY = center.y;
    this.centerZ = center.z;
    this.extentX = radius;
    this.extentY = radius;
    this.extentZ = radius;
  }
}

function roundDown(value: number): number {
  return value - Math.abs(value) * roundingGrowth - smallestStep;
}

function roundUp(value: number): number {
  return value + Math.abs(value) * roundingGrowth + smallestStep;
}
