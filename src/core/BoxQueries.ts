import { maxCoordinate, nodeSize, nodeWidth, nodeWidthBits } from '../utils/boxNodes.js';
import type { BoxSlots } from './BoxSlots.js';

/** Bit of the slot state to read: the visible instances, or every instance. */
export const visibleBit = 0;
export const leafBit = 1;

const everyPlane = 0b111111;
/** LOD level of a node whose box crosses a threshold. */
const unknownLevel = 255;
/** Nodes left to visit. Nothing in this file calls back, so every query can share them. */
const nodeStack = new Uint32Array(256);
const levelStack = new Uint8Array(256);
const planeStack = new Uint8Array(256);
const lodStack = new Uint8Array(256);
/** Per plane and axis, offsets in a node of the box sides farthest along the plane normal and farthest against it. */
const farSides = new Uint32Array(18);
const nearSides = new Uint32Array(18);

/**
 * Writes the IDs whose boxes intersect the frustum.
 * @param stateBit `visibleBit` or `leafBit`.
 * @returns Their count.
 */
export function selectBoxes(leaves: BoxSlots, planes: Float64Array, stateBit: number, target: Uint32Array): number {
  writeSides(planes);

  const count = leaves.nodes.depth > 0 ? selectTreeBoxes(leaves, planes, stateBit, target) : 0;

  return selectLooseBoxes(leaves, planes, stateBit, target, count, 1);
}

/**
 * As `selectBoxes` for visible instances, by distance level. The IDs whose nodes cross a threshold are written at the end of the first array.
 * @param position Camera position in the space of the boxes.
 * @param thresholds Squared distance from which each level is used; the first one is ignored.
 * @returns Start of the IDs without a level.
 */
export function selectBoxLevels(
  leaves: BoxSlots, planes: Float64Array, position: Float64Array, thresholds: Float64Array, targets: Uint32Array[], counts: Uint32Array
): number {
  const last = targets[0].length - 1;

  writeSides(planes);

  const start = selectLooseBoxes(leaves, planes, visibleBit, targets[0], last, -1) + 1;

  return leaves.nodes.depth > 0 ? selectTreeBoxLevels(leaves, planes, position, thresholds, targets, counts, start) : start;
}

/**
 * Writes the IDs whose boxes are crossed by the ray `(ox, oy, oz) + t (dx, dy, dz)` with `t` between `near` and `far`.
 * The distance to a side parallel to the ray that contains its origin is `NaN`, which fails every comparison and so counts as inside.
 * @returns Their count.
 */
// eslint-disable-next-line max-lines-per-function, max-params, complexity -- hot path: one traversal with the ray in locals
export function selectRayBoxes(
  leaves: BoxSlots, ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, near: number, far: number, target: Uint32Array
): number {
  const ix = 1 / dx, iy = 1 / dy, iz = 1 / dz;
  const x0 = ix < 0 ? nodeWidth : 0, x1 = nodeWidth - x0;
  const y0 = nodeWidth * (iy < 0 ? 3 : 2), y1 = nodeWidth * 5 - y0;
  const z0 = nodeWidth * (iz < 0 ? 5 : 4), z1 = nodeWidth * 9 - z0;
  const ids = leaves.ids;
  const levels = leaves.nodes.levels;
  const looseEnd = leaves.treeSlots + leaves.looseCount;
  let loose = leaves.treeSlots;
  let top = pushRoot(leaves);
  let count = 0;

  while (top > 0 || loose < looseEnd) {
    const isTreeNode = top > 0;
    const level = isTreeNode ? levelStack[--top] : 0;
    const node = isTreeNode ? nodeStack[top] : loose >> nodeWidthBits;
    const end = isTreeNode ? nodeWidth : Math.min(nodeWidth, looseEnd - loose);
    const boxes = levels[level];

    if (!isTreeNode) {
      loose += nodeWidth;
    }

    for (let k = 0; k < end; k++) {
      const box = node * nodeSize + k;
      const tx0 = (boxes[box + x0] - ox) * ix, tx1 = (boxes[box + x1] - ox) * ix;
      const tz0 = (boxes[box + z0] - oz) * iz, tz1 = (boxes[box + z1] - oz) * iz;

      if (tx0 > tz1 || tz0 > tx1 || tx0 > far || tx1 < near || tz0 > far || tz1 < near) continue;

      const ty0 = (boxes[box + y0] - oy) * iy, ty1 = (boxes[box + y1] - oy) * iy;

      if (ty0 > tx1 || ty0 > tz1 || tx0 > ty1 || tz0 > ty1 || ty0 > far || ty1 < near) continue;

      const child = (node << nodeWidthBits) + k;

      if (level > 0) {
        levelStack[top] = level - 1;
        nodeStack[top++] = child;
      } else {
        target[count++] = ids[child];
      }
    }
  }

  return count;
}

/**
 * Writes the IDs whose boxes intersect `query` (`minX maxX minY maxY minZ maxZ`), kept below the coordinates of empty boxes.
 * @returns Their count.
 */
// eslint-disable-next-line max-lines-per-function, complexity -- hot path: one traversal with the box in locals
export function selectOverlappingBoxes(leaves: BoxSlots, query: Float64Array, target: Uint32Array): number {
  const minX = query[0], minY = query[2], minZ = query[4];
  const maxX = Math.min(query[1], maxCoordinate), maxY = Math.min(query[3], maxCoordinate), maxZ = Math.min(query[5], maxCoordinate);
  const ids = leaves.ids;
  const levels = leaves.nodes.levels;
  const looseEnd = leaves.treeSlots + leaves.looseCount;
  let loose = leaves.treeSlots;
  let top = pushRoot(leaves);
  let count = 0;

  while (top > 0 || loose < looseEnd) {
    const isTreeNode = top > 0;
    const level = isTreeNode ? levelStack[--top] : 0;
    const node = isTreeNode ? nodeStack[top] : loose >> nodeWidthBits;
    const end = isTreeNode ? nodeWidth : Math.min(nodeWidth, looseEnd - loose);
    const boxes = levels[level];

    if (!isTreeNode) {
      loose += nodeWidth;
    }

    for (let k = 0; k < end; k++) {
      const box = node * nodeSize + k;

      if (boxes[box] > maxX || boxes[box + nodeWidth] < minX || boxes[box + nodeWidth * 2] > maxY || boxes[box + nodeWidth * 3] < minY
        || boxes[box + nodeWidth * 4] > maxZ || boxes[box + nodeWidth * 5] < minZ) continue;

      const child = (node << nodeWidthBits) + k;

      if (level > 0) {
        levelStack[top] = level - 1;
        nodeStack[top++] = child;
      } else {
        target[count++] = ids[child];
      }
    }
  }

  return count;
}

/** Starts a traversal at the root; returns the size of the stack. */
function pushRoot(leaves: BoxSlots): number {
  if (leaves.nodes.depth === 0) return 0;

  nodeStack[0] = 0;
  levelStack[0] = leaves.nodes.depth - 1;
  planeStack[0] = everyPlane;
  lodStack[0] = unknownLevel;
  return 1;
}

function writeSides(planes: Float64Array): void {
  for (let plane = 0; plane < 6; plane++) {
    for (let axis = 0; axis < 3; axis++) {
      const isPositive = planes[plane * 4 + axis] > 0 ? 1 : 0;

      farSides[plane * 3 + axis] = (axis * 2 + isPositive) * nodeWidth;
      nearSides[plane * 3 + axis] = (axis * 2 + 1 - isPositive) * nodeWidth;
    }
  }
}

/** Planes with a box entirely inside are not tested again below it; nodes inside every plane are copied as a range of slots. */
// eslint-disable-next-line max-lines-per-function -- hot path: one traversal over the flat arrays
function selectTreeBoxes(leaves: BoxSlots, planes: Float64Array, stateBit: number, target: Uint32Array): number {
  const levels = leaves.nodes.levels;
  const ids = leaves.ids;
  const states = leaves.states;
  let count = 0;
  let top = pushRoot(leaves);

  while (top > 0) {
    const level = levelStack[--top];
    const node = nodeStack[top];
    const nodePlanes = planeStack[top];
    const boxes = levels[level];

    for (let k = nodeWidth - 1; k >= 0; k--) {
      const childPlanes = getCrossedPlanes(boxes, node * nodeSize + k, planes, nodePlanes, level > 0);

      if (childPlanes < 0) continue;

      const child = (node << nodeWidthBits) + k;

      if (level === 0) {
        target[count] = ids[child];
        count += (states[child] >> stateBit) & 1;
        continue;
      }

      if (childPlanes !== 0) {
        levelStack[top] = level - 1;
        nodeStack[top] = child;
        planeStack[top++] = childPlanes;
        continue;
      }

      count = copyNodeIds(leaves, level, child, stateBit, target, count);
    }
  }

  return count;
}

/** As `selectTreeBoxes`; below a node whose box is within one distance level, distances are not measured again. */
// eslint-disable-next-line max-lines-per-function -- hot path: one traversal over the flat arrays
function selectTreeBoxLevels(
  leaves: BoxSlots, planes: Float64Array, position: Float64Array, thresholds: Float64Array, targets: Uint32Array[], counts: Uint32Array,
  unmeasuredEnd: number
): number {
  const levels = leaves.nodes.levels;
  const ids = leaves.ids;
  const states = leaves.states;
  const unmeasured = targets[0];
  let unmeasuredStart = unmeasuredEnd;
  let top = pushRoot(leaves);

  while (top > 0) {
    const level = levelStack[--top];
    const node = nodeStack[top];
    const nodePlanes = planeStack[top];
    const nodeLOD = lodStack[top];
    const boxes = levels[level];

    for (let k = nodeWidth - 1; k >= 0; k--) {
      const box = node * nodeSize + k;
      const childPlanes = getCrossedPlanes(boxes, box, planes, nodePlanes, level > 0);

      if (childPlanes < 0) continue;

      const child = (node << nodeWidthBits) + k;

      if (level === 0 && nodeLOD === unknownLevel) {
        unmeasured[unmeasuredStart - 1] = ids[child];
        unmeasuredStart -= states[child] & 1;
        continue;
      }

      if (level === 0) {
        targets[nodeLOD][counts[nodeLOD]] = ids[child];
        counts[nodeLOD] += states[child] & 1;
        continue;
      }

      const childLOD = nodeLOD === unknownLevel ? getBoxLevel(boxes, box, position, thresholds) : nodeLOD;

      if (childPlanes !== 0 || childLOD === unknownLevel) {
        levelStack[top] = level - 1;
        nodeStack[top] = child;
        planeStack[top] = childPlanes;
        lodStack[top++] = childLOD;
        continue;
      }

      counts[childLOD] = copyNodeIds(leaves, level, child, visibleBit, targets[childLOD], counts[childLOD]);
    }
  }

  return unmeasuredStart;
}

/** Writes the IDs below a node, whose slots are consecutive, from `start` on, and returns the next position. */
function copyNodeIds(leaves: BoxSlots, level: number, node: number, stateBit: number, target: Uint32Array, start: number): number {
  const ids = leaves.ids;
  const states = leaves.states;
  const first = node << (nodeWidthBits * level);
  const end = Math.min(first + (1 << (nodeWidthBits * level)), leaves.treeSize);
  let position = start;

  if (leaves.unseenCount === 0) {
    for (let slot = first; slot < end; slot++) {
      target[position++] = ids[slot];
    }

    return position;
  }

  for (let slot = first; slot < end; slot++) {
    target[position] = ids[slot];
    position += (states[slot] >> stateBit) & 1;
  }

  return position;
}

/** Planes of `mask` that the box at `box` crosses, or -1 when it is outside one. Leaves (`isNode` false) are only tested for the latter. */
function getCrossedPlanes(boxes: Float32Array, box: number, planes: Float64Array, mask: number, isNode: boolean): number {
  let crossed = mask;

  for (let plane = 0; plane < 6; plane++) {
    if ((mask & (1 << plane)) === 0) continue;

    const p = plane * 4;
    const side = plane * 3;
    const nx = planes[p], ny = planes[p + 1], nz = planes[p + 2], d = planes[p + 3];

    if (nx * boxes[box + farSides[side]] + ny * boxes[box + farSides[side + 1]] + nz * boxes[box + farSides[side + 2]] + d < 0) return -1;

    if (isNode && nx * boxes[box + nearSides[side]] + ny * boxes[box + nearSides[side + 1]] + nz * boxes[box + nearSides[side + 2]] + d >= 0) {
      crossed ^= 1 << plane;
    }
  }

  return crossed;
}

/** Distance level of every point of the box at `box`, or `unknownLevel` when it crosses a threshold. */
function getBoxLevel(boxes: Float32Array, box: number, position: Float64Array, thresholds: Float64Array): number {
  let nearestSq = 0;
  let farthestSq = 0;

  for (let axis = 0; axis < 3; axis++) {
    const side = box + axis * nodeWidth * 2;
    const toMin = boxes[side] - position[axis];
    const toMax = position[axis] - boxes[side + nodeWidth];
    const outside = Math.max(toMin, toMax, 0);
    const farthest = Math.max(-toMin, -toMax);

    nearestSq += outside * outside;
    farthestSq += farthest * farthest;
  }

  const level = getDistanceLevel(nearestSq, thresholds);

  return level === getDistanceLevel(farthestSq, thresholds) ? level : unknownLevel;
}

function getDistanceLevel(distanceSq: number, thresholds: Float64Array): number {
  let level = thresholds.length - 1;

  while (level > 0 && distanceSq < thresholds[level]) {
    level--;
  }

  return level;
}

/**
 * Writes the IDs of the loose slots from `start` on, up (`step` 1) or down (-1), and returns the next position. Without early exits, as
 * `SphereIndex.select`.
 */
// eslint-disable-next-line max-lines-per-function -- hot path: one pass over the boxes with the planes in locals
function selectLooseBoxes(leaves: BoxSlots, planes: Float64Array, stateBit: number, target: Uint32Array, start: number, step: number): number {
  const boxes = leaves.nodes.levels[0];
  const ids = leaves.ids;
  const states = leaves.states;
  const ax = planes[0], ay = planes[1], az = planes[2], aw = planes[3], a0 = farSides[0], a1 = farSides[1], a2 = farSides[2];
  const bx = planes[4], by = planes[5], bz = planes[6], bw = planes[7], b0 = farSides[3], b1 = farSides[4], b2 = farSides[5];
  const cx = planes[8], cy = planes[9], cz = planes[10], cw = planes[11], c0 = farSides[6], c1 = farSides[7], c2 = farSides[8];
  const dx = planes[12], dy = planes[13], dz = planes[14], dw = planes[15], d0 = farSides[9], d1 = farSides[10], d2 = farSides[11];
  const ex = planes[16], ey = planes[17], ez = planes[18], ew = planes[19], e0 = farSides[12], e1 = farSides[13], e2 = farSides[14];
  const fx = planes[20], fy = planes[21], fz = planes[22], fw = planes[23], f0 = farSides[15], f1 = farSides[16], f2 = farSides[17];
  let position = start;

  for (let slot = leaves.treeSlots, end = leaves.treeSlots + leaves.looseCount; slot < end; slot++) {
    const box = (slot >> nodeWidthBits) * nodeSize + (slot & (nodeWidth - 1));
    const isSelected = (states[slot] >> stateBit)
      & (+(ax * boxes[box + a0] + ay * boxes[box + a1] + az * boxes[box + a2] + aw >= 0))
      & (+(bx * boxes[box + b0] + by * boxes[box + b1] + bz * boxes[box + b2] + bw >= 0))
      & (+(cx * boxes[box + c0] + cy * boxes[box + c1] + cz * boxes[box + c2] + cw >= 0))
      & (+(dx * boxes[box + d0] + dy * boxes[box + d1] + dz * boxes[box + d2] + dw >= 0))
      & (+(ex * boxes[box + e0] + ey * boxes[box + e1] + ez * boxes[box + e2] + ew >= 0))
      & (+(fx * boxes[box + f0] + fy * boxes[box + f1] + fz * boxes[box + f2] + fw >= 0));

    target[position] = ids[slot];
    position += step * isSelected;
  }

  return position;
}
