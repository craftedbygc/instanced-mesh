import { describe, expect, it } from 'vitest';
import { Box3, Matrix4, Quaternion, Vector3 } from 'three';
import { LeafBounds } from '../../src/core/LeafBounds.js';
import { readBox } from '../../src/utils/boxNodes.js';
import { matrixItemSize, readRows, writeRows } from '../helpers/affineRows.js';

const transforms = [
  new Matrix4(),
  new Matrix4().compose(new Vector3(-4, 5, 0.5), new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), 0.7), new Vector3(-2, 3, 0.5)),
  new Matrix4().compose(new Vector3(1e4 + 0.1, -3e3, 5e3), new Quaternion(0.2, -0.4, 0.1, 0.9).normalize(), new Vector3(1.5, 1.5, 1.5)),
  new Matrix4().compose(new Vector3(0, 0, -9), new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -1.1), new Vector3(0, 4, -1))
];

/** Float32 affine rows of every matrix, as instance matrices are stored. */
function storeMatrices(matrices: Matrix4[]): Float32Array {
  const array = new Float32Array(matrices.length * matrixItemSize);
  for (let i = 0; i < matrices.length; i++) writeRows(matrices[i], array, i * matrixItemSize);
  return array;
}

function boxBounds(center: Vector3, extent: Vector3, margin = 0): LeafBounds {
  return Object.assign(new LeafBounds(false, margin), {
    centerX: center.x, centerY: center.y, centerZ: center.z, extentX: extent.x, extentY: extent.y, extentZ: extent.z, hasBounds: true
  });
}

function sphereBounds(radius: number, margin = 0): LeafBounds {
  return Object.assign(new LeafBounds(true, margin), { radius, useSphere: true, hasBounds: true });
}

/** Boxes of the matrices, whose IDs are their positions, one per slot. */
function writeBoxes(bounds: LeafBounds, matrices: Float32Array): Box3[] {
  const count = matrices.length / matrixItemSize;
  const boxes = new Float32Array(Math.ceil(count / 8) * 48);
  bounds.writeBoxes(matrices, boxes, Uint32Array.from({ length: count }, (_value, id) => id), null, 0, count, null);
  return Array.from({ length: count }, (_value, slot) => {
    const box = new Box3();
    readBox(boxes, slot, box);
    return box;
  });
}

/** Box of the eight transformed corners, in doubles, with the float32 matrix: the exact box of the transformed box. */
function cornerBox(matrix: Matrix4, center: Vector3, extent: Vector3): Box3 {
  const box = new Box3();
  for (let corner = 0; corner < 8; corner++) {
    const point = new Vector3(
      center.x + ((corner & 1) === 0 ? -extent.x : extent.x),
      center.y + ((corner & 2) === 0 ? -extent.y : extent.y),
      center.z + ((corner & 4) === 0 ? -extent.z : extent.z)
    );
    box.expandByPoint(point.applyMatrix4(matrix));
  }
  return box;
}

/** The stored box contains `expected` and exceeds it by at most `slack` per side. */
function expectConservative(stored: Box3, expected: Box3, slack: number): void {
  for (const axis of ['x', 'y', 'z'] as const) {
    expect(stored.min[axis]).toBeLessThanOrEqual(expected.min[axis]);
    expect(stored.max[axis]).toBeGreaterThanOrEqual(expected.max[axis]);
    expect(expected.min[axis] - stored.min[axis]).toBeLessThanOrEqual(slack * Math.max(1, Math.abs(expected.min[axis])));
    expect(stored.max[axis] - expected.max[axis]).toBeLessThanOrEqual(slack * Math.max(1, Math.abs(expected.max[axis])));
  }
}

describe('LeafBounds.writeBoxes', () => {
  it.each([0, 0.75])('writes float32 boxes containing the transformed corners, also with negative, zero and far transforms (margin %s)', (margin) => {
    const matrices = storeMatrices(transforms);
    const center = new Vector3(0.3, -0.2, 0.1);
    const extent = new Vector3(0.4, 1.5, 2);
    const boxes = writeBoxes(boxBounds(center, extent, margin), matrices);
    for (let id = 0; id < transforms.length; id++) {
      const expected = cornerBox(readRows(matrices, id * matrixItemSize), center, extent).expandByScalar(margin);
      expectConservative(boxes[id], expected, 2 ** -20);
    }
  });

  it.each([0, 0.75])('writes float32 boxes containing the sphere scaled by the largest axis scale around the translation (margin %s)', (margin) => {
    const matrices = storeMatrices(transforms);
    const boxes = writeBoxes(sphereBounds(1.75, margin), matrices);
    for (let id = 0; id < transforms.length; id++) {
      const matrix = readRows(matrices, id * matrixItemSize);
      const radius = 1.75 * matrix.getMaxScaleOnAxis() + margin;
      const center = new Vector3().setFromMatrixPosition(matrix);
      expectConservative(boxes[id], new Box3(center.clone().subScalar(radius), center.clone().addScalar(radius)), 2 ** -20);
    }
  });

  it('writes the listed slots, or the slots of a range whose ID is flagged', () => {
    const matrices = storeMatrices([0, 10, 20, 30].map((x) => new Matrix4().makeTranslation(x, 0, 0)));
    const bounds = boxBounds(new Vector3(), new Vector3(1, 1, 1));
    const ids = Uint32Array.of(3, 1, 0, 2);
    const centers = (boxes: Float32Array): number[] => [0, 1, 2, 3].map((slot) => (boxes[slot] + boxes[slot + 8]) / 2);
    const listed = new Float32Array(48).fill(-1);
    const flagged = new Float32Array(48).fill(-1);

    bounds.writeBoxes(matrices, listed, ids, Uint32Array.of(9, 3, 0, 9), 1, 3, null);
    bounds.writeBoxes(matrices, flagged, ids, null, 1, 4, Uint8Array.of(1, 0, 1, 1));

    expect(centers(listed)).toEqual([30, -1, -1, 20]);
    expect(centers(flagged)).toEqual([-1, -1, 0, 20]);
  });
});

/** Double values around float32 rounding hazards: zeros, subnormals, values below the float32 range, binade boundaries, doubles next to float32 values and midpoints. */
function roundingHazards(): number[] {
  const values = [0, -0, 1e-45, 1e-50, 2 ** -149, 2 ** -150, 3 * 2 ** -150, 2 ** -126, 2 ** -126 - 2 ** -149, 1.17e-38, 0.1, 1 / 3, 3e38];
  for (let exponent = -140; exponent <= 120; exponent += 3) {
    const value = 2 ** exponent;
    const above = Math.fround(value * (1 + 2 ** -23));
    values.push(value, value * (1 + 2 ** -52), value * (1 - 2 ** -53), (value + above) / 2, Math.fround(value * 1.7), Math.fround(value * 1.7) * (1 + 2 ** -52));
  }
  const count = values.length;
  for (let i = 0; i < count; i++) values.push(-values[i]);
  return values;
}

/** Stored bounds lie outside the double value by at most `2.5` float32 ulps (normal range) or a few subnormal steps. */
function outwardLimit(value: number): number {
  return Math.abs(value) * 1.25 * 2 ** -22 + 2 ** -147;
}

describe('float32 outward rounding', () => {
  it('stores zeros, subnormals, binade boundaries and midpoints inside float32 boxes no wider than 2.5 ulps', () => {
    const identity = storeMatrices([new Matrix4()]);
    for (const value of roundingHazards()) {
      const translated = storeMatrices([new Matrix4().makeTranslation(value, value, value)]);
      const translation = translated[3];
      const label = String(value);
      const [box] = writeBoxes(boxBounds(new Vector3(value, value, value), new Vector3()), identity);
      const [sphereBox] = writeBoxes(sphereBounds(0), translated);
      for (const axis of ['x', 'y', 'z'] as const) {
        expect(box.min[axis], label).toBeLessThanOrEqual(value);
        expect(box.max[axis], label).toBeGreaterThanOrEqual(value);
        expect(value - box.min[axis], label).toBeLessThanOrEqual(outwardLimit(value));
        expect(box.max[axis] - value, label).toBeLessThanOrEqual(outwardLimit(value));
        expect(sphereBox.min[axis], label).toBeLessThanOrEqual(translation);
        expect(sphereBox.max[axis], label).toBeGreaterThanOrEqual(translation);
        expect(translation - sphereBox.min[axis], label).toBeLessThanOrEqual(outwardLimit(translation));
      }
    }
  });
});
