import type { Box3 } from 'three';

/**
 * Boxes in nodes of eight slots, each node laid out as `minX[8] maxX[8] minY[8] maxY[8] minZ[8] maxZ[8]`. The box of node `n` of a level
 * is in slot `n` of the level above.
 */
export const nodeWidth = 8;

export const nodeWidthBits = 3;
/** Elements per node: also the distance between the same slot of consecutive nodes. */
export const nodeSize = nodeWidth * 6;
/** Stands for infinity in empty boxes: unlike `Infinity`, it stays finite when multiplied by 0. */
const emptyCoordinate = 1e30;

/** Above every coordinate of a real box and below the ones of empty boxes. */
export const maxCoordinate = 1e29;

/** Offset of the minimum X of a slot; its other coordinates follow every `nodeWidth` elements. */
export function getBoxOffset(slot: number): number {
  return (slot >> nodeWidthBits) * nodeSize + (slot & (nodeWidth - 1));
}

/** Copies the box of a slot into `target`; returns whether it is not empty. */
export function readBox(boxes: Float32Array, slot: number, target: Box3): boolean {
  const offset = getBoxOffset(slot);

  target.min.set(boxes[offset], boxes[offset + nodeWidth * 2], boxes[offset + nodeWidth * 4]);
  target.max.set(boxes[offset + nodeWidth], boxes[offset + nodeWidth * 3], boxes[offset + nodeWidth * 5]);
  return target.min.x <= target.max.x;
}

export function copyBox(boxes: Float32Array, from: number, to: number): void {
  const source = getBoxOffset(from);
  const target = getBoxOffset(to);

  for (let i = 0; i < nodeSize; i += nodeWidth) {
    boxes[target + i] = boxes[source + i];
  }
}

/** Writes a box that no box, ray or plane with a direction intersects. */
export function writeEmptyBox(boxes: Float32Array, slot: number): void {
  const offset = getBoxOffset(slot);

  for (let i = 0; i < nodeSize; i += nodeWidth * 2) {
    boxes[offset + i] = emptyCoordinate;
    boxes[offset + i + nodeWidth] = -emptyCoordinate;
  }
}

/** Whether the box of a slot of `boxes` is inside the box of a slot of `outerBoxes`. */
export function containsBox(outerBoxes: Float32Array, outerSlot: number, boxes: Float32Array, slot: number): boolean {
  const outer = getBoxOffset(outerSlot);
  const box = getBoxOffset(slot);

  for (let i = 0; i < nodeSize; i += nodeWidth * 2) {
    if (boxes[box + i] < outerBoxes[outer + i] || boxes[box + i + nodeWidth] > outerBoxes[outer + i + nodeWidth]) return false;
  }

  return true;
}

/** Writes the box of a node, expanded by `margin`, into its slot in the level above. */
export function writeNodeBox(children: Float32Array, node: number, parents: Float32Array, margin: number): void {
  let source = node * nodeSize;
  let target = getBoxOffset(node);

  for (let axis = 0; axis < 3; axis++) {
    let min = children[source];
    let max = children[source + nodeWidth];

    for (let k = 1; k < nodeWidth; k++) {
      const childMin = children[source + k];
      const childMax = children[source + nodeWidth + k];

      min = childMin < min ? childMin : min;
      max = childMax > max ? childMax : max;
    }

    parents[target] = min - margin;
    parents[target + nodeWidth] = max + margin;
    source += nodeWidth * 2;
    target += nodeWidth * 2;
  }
}

/** Position along a Morton curve of a point with coordinates in `[0, 1024)`, as a 30-bit integer. */
export function getMortonCode(x: number, y: number, z: number): number {
  return spreadBits(x) | (spreadBits(y) << 1) | (spreadBits(z) << 2);
}

function spreadBits(value: number): number {
  let bits = value | 0;

  bits = (bits | (bits << 16)) & 0x030000ff;
  bits = (bits | (bits << 8)) & 0x0300f00f;
  bits = (bits | (bits << 4)) & 0x030c30c3;
  bits = (bits | (bits << 2)) & 0x09249249;
  return bits;
}
