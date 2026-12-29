import { copyBox, nodeWidth, nodeWidthBits, writeEmptyBox } from '../utils/boxNodes.js';
import { homeSize, writeHomes } from '../utils/nodeHomes.js';
import { sortByPosition } from '../utils/positionSort.js';
import { prepareRadixSort, sortIds } from '../utils/radixSort.js';
import { BoxNodes } from './BoxNodes.js';
import type { LeafBounds } from './LeafBounds.js';

/** Slot of an ID without a leaf, and ID of a slot without one. */
export const missing = 0xffffffff;
/** Up to this number of leaves, testing every box is as fast as walking a tree. */
export const minTreeSize = 64;
/** Slot states: bit 0 for visible instances, bit 1 for every instance, bit 2 for loose ones that are not grouped again. */
export const visibleState = 1;
const vacantState = 0;
const leafState = 2;
const restlessState = 4;
const restlessBit = 2;

/**
 * Leaf boxes in flat arrays: a tree of nodes of eight, then loose slots tested one by one.
 *
 * The first slots of the tree are ordered along a Morton curve when it is built. Groups of leaves added since follow, each along a curve
 * of its own.
 */
export class BoxSlots {
  /** ID of each slot. */
  public readonly ids: Uint32Array;
  /** State of each slot: bit 0 for visible instances, bit 1 for every instance. */
  public readonly states: Uint8Array;
  /** Boxes of the slots and of the tree above them. */
  public readonly nodes: BoxNodes;
  public readonly slotById: Uint32Array;
  public readonly homes: Float32Array;
  /** Slots of the tree, a multiple of eight. */
  public treeSlots = 0;
  /** Slots of the tree up to its last leaf. */
  public treeSize = 0;
  /** Slots of the tree when it was built, before the groups. */
  public builtSlots = 0;
  public looseCount = 0;
  /** Loose leaves that are not grouped again. */
  public restlessCount = 0;
  /** Slots of the tree, below `treeSize`, without a visible instance. */
  public unseenCount = 0;
  private _groupedCount = 0;

  public constructor(margin: number, capacity: number) {
    // A quarter of the leaves outside the tree starts a new one. The rest is for those that leave until it is built.
    const spare = Math.max(minTreeSize, (capacity >> 2) + (capacity >> 3));
    const slotNodes = Math.ceil(capacity / nodeWidth) + Math.ceil(spare / nodeWidth) + 2;

    this.ids = new Uint32Array(slotNodes * nodeWidth);
    this.states = new Uint8Array(slotNodes * nodeWidth);
    this.nodes = new BoxNodes(margin, slotNodes);
    this.slotById = new Uint32Array(capacity).fill(missing);
    this.homes = new Float32Array(slotNodes * homeSize);
  }

  /** Slots in use after the tree that was built. */
  public get addedSlots(): number { return this.treeSlots + this.looseCount - this.builtSlots; }

  public get isFull(): boolean { return this.treeSlots + this.looseCount === this.ids.length; }

  /** Whether the slots suffice for a group, whose last node can have vacant ones. */
  public get hasRoomForGroup(): boolean { return this.treeSlots + this.looseCount + nodeWidth <= this.ids.length; }

  /** Forgets every leaf, except in `slotById`. */
  public reset(): void {
    this.treeSlots = 0;
    this.treeSize = 0;
    this.builtSlots = 0;
    this.looseCount = 0;
    this.restlessCount = 0;
    this.unseenCount = 0;
    this._groupedCount = 0;
    this.nodes.build(0);
  }

  /** Puts the `size` IDs with a leaf into a new tree. */
  public buildTree(matrices: Float32Array, leaves: LeafBounds, isVisible: Uint8Array, size: number): void {
    this.listIds(size);
    sortByPosition(matrices, size, this.ids);
    this.startTree(size);
    this.writeLeaves(matrices, leaves, isVisible, 0, size);
    this.nodes.build(this.treeSlots >> nodeWidthBits);
    writeHomes(this.homes, this.nodes.levels[1], 0, this.treeSlots >> nodeWidthBits);
  }

  /** Starts a tree of `size` leaves, whose slots are written next. */
  public startTree(size: number): void {
    this.reset();
    this.treeSize = size;
    this.treeSlots = Math.ceil(size / nodeWidth) * nodeWidth;
    this.builtSlots = this.treeSlots;
    this.emptySlots(size, this.treeSlots);
  }

  /** Adds a loose leaf, whose box is written later. */
  public appendLoose(id: number, visible: number): void {
    const slot = this.treeSlots + this.looseCount++;

    this.ids[slot] = id;
    this.states[slot] = leafState | visible;
    this.slotById[id] = slot;
  }

  /** Moves a leaf of the tree to a loose slot, if there is one; returns whether it did. */
  public makeLoose(slot: number, isRestless: boolean): boolean {
    if (this.isFull) return false;

    const target = this.treeSlots + this.looseCount++;

    this.moveLeaf(slot, target);
    this.vacate(slot);

    if (isRestless) {
      this.states[target] |= restlessState;
      this.restlessCount++;
    }

    return true;
  }

  public remove(id: number): void {
    const slot = this.slotById[id];

    this.slotById[id] = missing;

    if (slot < this.treeSlots) {
      this.vacate(slot);
    } else {
      this.removeLoose(slot);
    }
  }

  public setVisible(id: number, visible: number): void {
    const slot = this.slotById[id];
    const change = (this.states[slot] & visibleState) ^ visible;

    this.states[slot] ^= change;

    if (slot < this.treeSlots) {
      this.unseenCount += visible === 0 ? change : -change;
    }
  }

  /** When most slots of the groups are vacant, makes their leaves loose again to free those slots; returns whether it did. */
  public dissolveSparseGroups(): boolean {
    const start = this.builtSlots;

    if ((this._groupedCount + this.looseCount) * 2 > this.addedSlots) return false;

    this.unseenCount -= this.countUnseen(start, this.treeSize);
    this.looseCount = this.packLeaves(start, this.treeSlots + this.looseCount);
    this.treeSlots = start;
    this.treeSize = Math.min(this.treeSize, start);
    this._groupedCount = 0;
    this.nodes.resize(start >> nodeWidthBits);
    return true;
  }

  /**
   * Moves the loose leaves that are not restless to new nodes at the end of the tree, along a Morton curve through them.
   * @param sorted Scratch array for their IDs.
   */
  public groupLoose(matrices: Float32Array, leaves: LeafBounds, isVisible: Uint8Array, sorted: Uint32Array): void {
    const count = this.looseCount - this.restlessCount;
    const start = this.treeSlots;
    const end = start + Math.ceil(count / nodeWidth) * nodeWidth;

    this.takeCalmIds(count);
    this.makeRoom(start, end);
    sortByPosition(matrices, count, sorted);
    this.ids.set(sorted.subarray(0, count), start);
    this.unseenCount += start - this.treeSize;
    this.treeSlots = end;
    this.treeSize = start + count;
    this.looseCount = this.restlessCount;
    this._groupedCount += count;
    this.emptySlots(start + count, end);
    this.writeLeaves(matrices, leaves, isVisible, start, start + count);
    this.nodes.resize(end >> nodeWidthBits);
    this.nodes.refitLeafNodes(start >> nodeWidthBits, end >> nodeWidthBits);
    writeHomes(this.homes, this.nodes.levels[1], start >> nodeWidthBits, end >> nodeWidthBits);
  }

  /** Writes the leaves of the tree in some slots from their `ids`. */
  public writeLeaves(matrices: Float32Array, leaves: LeafBounds, isVisible: Uint8Array, start: number, end: number): void {
    const ids = this.ids;
    const states = this.states;
    const slotById = this.slotById;
    let visibleCount = 0;

    for (let slot = start; slot < end; slot++) {
      const id = ids[slot];
      const visible = isVisible[id];

      slotById[id] = slot;
      states[slot] = leafState | visible;
      visibleCount += visible;
    }

    this.unseenCount += end - start - visibleCount;
    leaves.writeBoxes(matrices, this.nodes.levels[0], ids, null, start, end, null);
  }

  /** Writes every ID with a leaf into the list to sort. */
  private listIds(size: number): void {
    const slotById = this.slotById;

    prepareRadixSort(size);

    const ids = sortIds;
    let count = 0;

    for (let id = 0, l = slotById.length; id < l; id++) {
      if (slotById[id] === missing) continue;
      ids[count++] = id;
    }
  }

  /** Leaves a slot of the tree vacant while its leaves are written. */
  public skipLeaf(slot: number): void {
    this.emptySlots(slot, slot + 1);
    this.unseenCount++;
  }

  private emptySlots(start: number, end: number): void {
    const boxes = this.nodes.levels[0];

    for (let slot = start; slot < end; slot++) {
      this.states[slot] = vacantState;
      this.ids[slot] = missing;
      writeEmptyBox(boxes, slot);
    }
  }

  private vacate(slot: number): void {
    this.unseenCount += this.states[slot] & visibleState;

    if (slot >= this.builtSlots) {
      this._groupedCount--;
    }

    this.emptySlots(slot, slot + 1);
    this.nodes.markShrunk(slot);
  }

  /** Fills the slot with the last loose leaf. */
  private removeLoose(slot: number): void {
    const last = this.treeSlots + --this.looseCount;

    this.restlessCount -= this.states[slot] >> restlessBit;

    if (slot !== last) {
      this.moveLeaf(last, slot);
    }
  }

  private moveLeaf(from: number, to: number): void {
    const id = this.ids[from];

    copyBox(this.nodes.levels[0], from, to);
    this.ids[to] = id;
    this.states[to] = this.states[from];
    this.slotById[id] = to;
  }

  private countUnseen(start: number, end: number): number {
    const states = this.states;
    let count = 0;

    for (let slot = start; slot < end; slot++) {
      count += ~states[slot] & visibleState;
    }

    return count;
  }

  /** Moves the leaves in the slots from `start` to `end` to the first of them, and returns their count. */
  private packLeaves(start: number, end: number): number {
    const ids = this.ids;
    let target = start;

    for (let slot = start; slot < end; slot++) {
      if (ids[slot] === missing) continue;

      if (slot !== target) {
        this.moveLeaf(slot, target);
      }

      target++;
    }

    return target - start;
  }

  private takeCalmIds(count: number): void {
    const ids = this.ids;
    const states = this.states;

    prepareRadixSort(count);

    const target = sortIds;
    let position = 0;

    for (let slot = this.treeSlots; position < count; slot++) {
      if ((states[slot] & restlessState) !== 0) continue;
      target[position++] = ids[slot];
    }
  }

  /** Moves the restless leaves in the slots from `start` to `end` after them, first to the slots of the others. */
  private makeRoom(start: number, end: number): void {
    const states = this.states;
    const looseEnd = start + this.looseCount;
    let target = end;

    for (let slot = start, l = Math.min(end, looseEnd); slot < l; slot++) {
      if ((states[slot] & restlessState) === 0) continue;

      while (target < looseEnd && (states[target] & restlessState) !== 0) {
        target++;
      }

      this.moveLeaf(slot, target++);
    }
  }
}
