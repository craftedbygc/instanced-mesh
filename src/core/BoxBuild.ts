import { getMortonCode, nodeWidth, nodeWidthBits } from '../utils/boxNodes.js';
import { getHomeDistanceSq, writeHomes } from '../utils/nodeHomes.js';
import { BoxSlots, missing } from './BoxSlots.js';
import { ChangeList } from './ChangeList.js';
import type { LeafBounds } from './LeafBounds.js';

const digitBits = 10;
const digitCount = 1 << digitBits;
const digitMask = digitCount - 1;
/** Sort passes over the 30 bits of a Morton code. */
const sortPasses = 3;
/** Steps in the order they run. */
const collectStep = 0;
const encodeStep = 1;
const sortStep = 2;
const writeStep = sortStep + sortPasses;
const finishStep = writeStep + 1;
/** Culling passes over which each step is spread, by its cost. */
const stepPasses = [4, 4, 2, 2, 2, 20, 1];

/**
 * A tree built over several culling passes, while another one keeps answering. Each pass does a fixed share of the work, whatever the
 * machine. Instances that change meanwhile are recorded, to be updated when the new tree takes over.
 */
export class BoxBuild {
  /** The new tree, or the memory for the next one. */
  public slots: BoxSlots;
  /** Whether a build is in progress. */
  public isRunning = false;
  /** IDs moved, shown, hidden, added or removed since the build started. */
  public readonly changes: ChangeList;
  /** Passes since the build started. */
  public passCount = 0;
  /** Instances left out of the tree because they moved away after they were sorted. */
  public leftCount = 0;
  private _step = 0;
  /** First ID, position or slot that the step has not visited. */
  private _cursor = 0;
  private _count = 0;
  private readonly _min = new Float64Array(3);
  private readonly _max = new Float64Array(3);
  private readonly _histogram = new Uint32Array(digitCount * sortPasses);

  public constructor(margin: number, capacity: number) {
    this.slots = new BoxSlots(margin, capacity);
    this.changes = new ChangeList(capacity);
  }

  /** Whether the new tree is complete. */
  public get isDone(): boolean { return this.isRunning && this._step > finishStep; }

  public start(): void {
    this.slots.slotById.fill(missing);
    this.isRunning = true;
    this.changes.clear();
    this.passCount = 0;
    this.leftCount = 0;
    this._step = 0;
    this._cursor = 0;
    this._count = 0;
    this._min.fill(Infinity);
    this._max.fill(-Infinity);
    this._histogram.fill(0);
  }

  /**
   * Does the share of one pass.
   * @param current The slots in use.
   */
  public advance(matrices: Float32Array, leaves: LeafBounds, current: BoxSlots, isVisible: Uint8Array): void {
    const total = this._step === collectStep ? current.slotById.length : this._count;
    const share = Math.ceil(total / stepPasses[this._step] / nodeWidth) * nodeWidth;
    const start = this._cursor;
    const end = Math.min(start + share, total);

    this.runStep(matrices, leaves, current, isVisible, start, end);
    this._cursor = end;

    if (end === total) {
      this._cursor = 0;
      this._step++;
    }
  }

  private runStep(matrices: Float32Array, leaves: LeafBounds, current: BoxSlots, isVisible: Uint8Array, start: number, end: number): void {
    const step = this._step;

    if (step === collectStep) {
      this.collect(matrices, current.slotById, start, end);
    } else if (step === encodeStep) {
      this.encode(matrices, start, end);
    } else if (step < writeStep) {
      this.sort(step - sortStep, start, end);
    } else if (step === writeStep) {
      this.write(matrices, leaves, current, isVisible, start, end);
    } else {
      this.slots.nodes.refitUpperNodes();
    }
  }

  /** Two lists of keys and two of IDs, in turns the source and the target of a sort pass. They use the memory of the boxes, written later. */
  private getScratch(list: number): Uint32Array {
    const boxes = this.slots.nodes.levels[0];
    const count = this.slots.ids.length;

    return new Uint32Array(boxes.buffer, list * count * 4, count);
  }

  /** Lists the IDs with a leaf, and measures the box around their positions. */
  // eslint-disable-next-line max-lines-per-function -- hot path: runs per instance, with the bounds in locals
  private collect(matrices: Float32Array, slotById: Uint32Array, start: number, end: number): void {
    const min = this._min;
    const max = this._max;
    const ids = this.getScratch(1);
    let count = this._count;
    let minX = min[0], minY = min[1], minZ = min[2];
    let maxX = max[0], maxY = max[1], maxZ = max[2];

    for (let id = start; id < end; id++) {
      if (slotById[id] === missing) continue;

      const x = matrices[id * 12 + 3], y = matrices[id * 12 + 7], z = matrices[id * 12 + 11];

      minX = x < minX ? x : minX;
      minY = y < minY ? y : minY;
      minZ = z < minZ ? z : minZ;
      maxX = x > maxX ? x : maxX;
      maxY = y > maxY ? y : maxY;
      maxZ = z > maxZ ? z : maxZ;
      ids[count++] = id;
    }

    this._count = count;
    min[0] = minX;
    min[1] = minY;
    min[2] = minZ;
    max[0] = maxX;
    max[1] = maxY;
    max[2] = maxZ;
  }

  /** Writes the Morton codes, clamped: instances may have left the box since it was measured. */
  private encode(matrices: Float32Array, start: number, end: number): void {
    const histogram = this._histogram;
    const keys = this.getScratch(0);
    const ids = this.getScratch(1);
    const minX = this._min[0], minY = this._min[1], minZ = this._min[2];
    const extent = Math.max(this._max[0] - minX, this._max[1] - minY, this._max[2] - minZ);
    const scale = extent > 0 ? digitMask / extent : 0;

    for (let i = start; i < end; i++) {
      const offset = ids[i] * 12;
      const x = clampDigit((matrices[offset + 3] - minX) * scale);
      const y = clampDigit((matrices[offset + 7] - minY) * scale);
      const z = clampDigit((matrices[offset + 11] - minZ) * scale);
      const key = getMortonCode(x, y, z);

      keys[i] = key;
      histogram[key & digitMask]++;
      histogram[digitCount + ((key >> digitBits) & digitMask)]++;
      histogram[digitCount * 2 + (key >> (digitBits * 2))]++;
    }
  }

  private sort(pass: number, start: number, end: number): void {
    const isLast = pass === sortPasses - 1;
    const source = (pass & 1) * 2;
    const target = 2 - source;

    if (start === 0) {
      this.sumHistogram(pass);
    }

    this.scatter(pass, start, end, this.getScratch(source), this.getScratch(source + 1), this.getScratch(target),
      isLast ? this.slots.ids : this.getScratch(target + 1));

    if (isLast && end === this._count) {
      this.slots.startTree(end);
      this.slots.nodes.layOut(this.slots.treeSlots >> nodeWidthBits);
    }
  }

  /** Turns the counts of a pass into the position of the first entry with each digit. */
  private sumHistogram(pass: number): void {
    const histogram = this._histogram;
    let sum = 0;

    for (let i = pass * digitCount, l = i + digitCount; i < l; i++) {
      const count = histogram[i];

      histogram[i] = sum;
      sum += count;
    }
  }

  private scatter(pass: number, start: number, end: number, keys: Uint32Array, ids: Uint32Array, targetKeys: Uint32Array, targetIds: Uint32Array): void {
    const histogram = this._histogram;
    const base = pass * digitCount;
    const shift = pass * digitBits;

    for (let i = start; i < end; i++) {
      const key = keys[i];
      const position = histogram[base + ((key >> shift) & digitMask)]++;

      targetKeys[position] = key;
      targetIds[position] = ids[i];
    }
  }

  /** Leaves out the instances that moved away since they were sorted: they would stretch their node. */
  private write(matrices: Float32Array, leaves: LeafBounds, current: BoxSlots, isVisible: Uint8Array, start: number, end: number): void {
    const slots = this.slots;
    const nodes = slots.nodes;
    const startNode = start >> nodeWidthBits;
    const endNode = Math.ceil(end / nodeWidth);
    let first = start;

    for (let slot = start; slot < end; slot++) {
      if (!this.hasLeft(current, slots.ids[slot])) continue;

      slots.writeLeaves(matrices, leaves, isVisible, first, slot);
      slots.skipLeaf(slot);
      this.leftCount++;
      first = slot + 1;
    }

    slots.writeLeaves(matrices, leaves, isVisible, first, end);
    nodes.refitLeafNodes(startNode, endNode);
    writeHomes(slots.homes, nodes.levels[1], startNode, endNode);
  }

  /** Whether an ID changed since the build started, and left its node, or has no leaf any more. */
  private hasLeft(current: BoxSlots, id: number): boolean {
    if (this.changes.flags[id] === 0) return false;

    const slot = current.slotById[id];

    return slot >= current.builtSlots || getHomeDistanceSq(current.homes, current.nodes.levels[0], slot) > 1;
  }
}

function clampDigit(value: number): number {
  return Math.min(Math.max(value, 0), digitMask);
}
