import { getBoxOffset, nodeWidth, nodeWidthBits } from './boxNodes.js';

/** Elements per node: the center of its box when it was built, and the squared distance from which leaves are too far from it. */
export const homeSize = 4;
/** That distance, in node radii (squared). */
const leaveFactorSq = 1.5 ** 2;

/** Writes the homes of some nodes from their boxes. */
export function writeHomes(homes: Float32Array, nodeBoxes: Float32Array, start: number, end: number): void {
  for (let node = start; node < end; node++) {
    const box = getBoxOffset(node);
    const home = node * homeSize;
    const halfX = (nodeBoxes[box + nodeWidth] - nodeBoxes[box]) * 0.5;
    const halfY = (nodeBoxes[box + nodeWidth * 3] - nodeBoxes[box + nodeWidth * 2]) * 0.5;
    const halfZ = (nodeBoxes[box + nodeWidth * 5] - nodeBoxes[box + nodeWidth * 4]) * 0.5;

    homes[home] = nodeBoxes[box] + halfX;
    homes[home + 1] = nodeBoxes[box + nodeWidth * 2] + halfY;
    homes[home + 2] = nodeBoxes[box + nodeWidth * 4] + halfZ;
    homes[home + 3] = (halfX * halfX + halfY * halfY + halfZ * halfZ) * leaveFactorSq;
  }
}

/**
 * Whether the box of a node is so close to its home on every axis that no leaf is too far: a point farther than `reach * sqrt(3)` is
 * farther than `reach` on one of them.
 */
export function staysHome(homes: Float32Array, nodeBoxes: Float32Array, node: number): boolean {
  const box = getBoxOffset(node);
  const home = node * homeSize;
  const reach = Math.sqrt(homes[home + 3] / 3);

  return staysWithin(nodeBoxes, box, homes[home], reach) && staysWithin(nodeBoxes, box + nodeWidth * 2, homes[home + 1], reach)
    && staysWithin(nodeBoxes, box + nodeWidth * 4, homes[home + 2], reach);
}

/** Squared distance of a leaf from the home of its node, relative to the one from which it is too far. */
export function getHomeDistanceSq(homes: Float32Array, boxes: Float32Array, slot: number): number {
  const box = getBoxOffset(slot);
  const home = (slot >> nodeWidthBits) * homeSize;
  const x = (boxes[box] + boxes[box + nodeWidth]) * 0.5 - homes[home];
  const y = (boxes[box + nodeWidth * 2] + boxes[box + nodeWidth * 3]) * 0.5 - homes[home + 1];
  const z = (boxes[box + nodeWidth * 4] + boxes[box + nodeWidth * 5]) * 0.5 - homes[home + 2];

  return (x * x + y * y + z * z) / homes[home + 3];
}

function staysWithin(nodeBoxes: Float32Array, axis: number, center: number, reach: number): boolean {
  return nodeBoxes[axis] >= center - reach && nodeBoxes[axis + nodeWidth] <= center + reach;
}
