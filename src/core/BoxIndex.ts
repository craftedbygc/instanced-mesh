import type { Box3 } from 'three';
import {
  containsBox, copyBox, getBoxOffset, getMortonCode, nodeWidth, nodeWidthBits, readBox, writeEmptyBox
} from '../utils/boxNodes.js';
import { prepareRadixSort, radixSort, sortDepthBits, sortIds } from '../utils/radixSort.js';
import { BoxNodes } from './BoxNodes.js';
import { ChangeList } from './ChangeList.js';
import type { LeafBounds } from './LeafBounds.js';

/** Slot of an ID without a leaf, and ID of a slot without one. */
const missing = 0xffffffff;
/** Slot of an ID that gets one at the next build. */
const pending = 0xfffffffe;
/** Slot states: bit 0 for visible instances, bit 1 for every instance. */
const vacantState = 0;
const hiddenState = 2;
const visibleState = 3;
/** Up to this size, testing every box is as fast as walking a tree. */
const minTreeSize = 64;
/** An instance leaves its node beyond this many times the node radius (squared) from its center. */
const leaveFactorSq = 1.5 ** 2;
/** Passes a tree must last to be worth building. */
const minTreeLifetime = 120;
/** Consecutive passes with few changes before a tree is built again. */
const calmPassCount = 60;

/**
 * Leaf boxes of the instances in flat arrays: a tree of nodes of eight, then loose slots tested one by one.
 *
 * The first `treeSlots` slots are the leaves of the tree, ordered along a Morton curve when it is built. The loose slots after them hold
 * the instances added since, and those that moved too far from their node, which would stretch the boxes above it. Changes are recorded,
 * and applied by `refresh`.
 */
export class BoxIndex {
  /** Leaves in the index. */
  public size = 0;
  /** ID of each slot. */
  public ids = new Uint32Array(0);
  /** State of each slot: bit 0 for visible instances, bit 1 for every instance. */
  public states = new Uint8Array(0);
  /** Boxes of the slots and of the tree above them. */
  public readonly nodes: BoxNodes;
  /** Slots of the tree, a multiple of eight. */
  public treeSlots = 0;
  /** Slots of the tree used when it was built. */
  public treeSize = 0;
  public looseCount = 0;
  /** Slots of the tree, below `treeSize`, without a visible instance. */
  public unseenCount = 0;
  private readonly _leaves: LeafBounds;
  private _slotById = new Uint32Array(0);
  private _isVisible = new Uint8Array(0);
  private _changes = new ChangeList(0);
  /** Center and squared reach of each node when the tree was built. */
  private _homes = new Float32Array(0);
  private _pendingCount = 0;
  /** Whether the tree was given up because instances kept leaving it. */
  private _isFlat = false;
  private _passCount = 0;
  private _calmPasses = 0;

  public constructor(leaves: LeafBounds, capacity: number) {
    this._leaves = leaves;
    this.nodes = new BoxNodes(leaves.margin);
    this.allocate(capacity);
  }

  public get capacity(): number { return this._slotById.length; }

  public has(id: number): boolean {
    return id < this._slotById.length && this._slotById[id] !== missing;
  }

  /** Adds an ID to the next build, which must follow. */
  public addPending(id: number, visible: boolean): void {
    this._isVisible[id] = visible ? 1 : 0;
    this._slotById[id] = pending;
    this._pendingCount++;
    this.size++;
  }

  public insert(id: number, visible: boolean): void {
    if (this.has(id)) {
      this.setVisible(id, visible);
      this.move(id);
      return;
    }

    if (this.treeSlots + this.looseCount === this.ids.length) {
      this.addPending(id, visible);
      return;
    }

    this._isVisible[id] = visible ? 1 : 0;
    this.size++;
    this.appendLoose(id);
    this._changes.mark(id);
  }

  public delete(id: number): void {
    if (!this.has(id)) return;

    const slot = this._slotById[id];

    this._slotById[id] = missing;
    this.size--;

    if (slot === pending) {
      this._pendingCount--;
    } else if (slot < this.treeSlots) {
      this.vacate(slot);
    } else {
      this.removeLoose(slot);
    }
  }

  /** Records a change of the matrix of an ID. */
  public move(id: number): void {
    if (this.has(id)) {
      this._changes.mark(id);
    }
  }

  public setVisible(id: number, visible: boolean): void {
    const isVisible = visible ? 1 : 0;

    if (!this.has(id) || this._isVisible[id] === isVisible) return;

    const slot = this._slotById[id];

    this._isVisible[id] = isVisible;

    if (slot === pending) return;

    this.states[slot] = visible ? visibleState : hiddenState;

    if (slot < this.treeSlots) {
      this.unseenCount += visible ? -1 : 1;
    }
  }

  public clear(): void {
    this.resetSlots();
    this._slotById.fill(missing);
    this.size = 0;
    this._isFlat = false;
  }

  /** Changes the capacity. The leaves get new slots at the next refresh. */
  public resize(capacity: number): void {
    const slotById = this._slotById;
    const isVisible = this._isVisible;

    this.allocate(capacity);

    for (let id = 0, l = Math.min(capacity, slotById.length); id < l; id++) {
      if (slotById[id] === missing) continue;
      this.addPending(id, isVisible[id] === 1);
    }
  }

  /** Applies the recorded changes before a selection or query, and counts it. */
  public startPass(matrices: Float32Array): void {
    this.countPass(this._changes.count);
    this.refresh(matrices);
  }

  /** Applies the recorded changes. */
  public refresh(matrices: Float32Array): void {
    const changeCount = this._changes.count;

    if (this._pendingCount > 0 || this._calmPasses > calmPassCount) {
      this.build(matrices);
      return;
    }

    if (changeCount > 0) {
      this.applyChanges(matrices, changeCount);
    }

    this.nodes.refitDirty();

    if (this._isFlat || this.looseCount <= Math.max(minTreeSize, this.size >> 2)) return;

    if (this.treeSlots > 0 && this._passCount < minTreeLifetime) {
      this.flatten(matrices);
    } else {
      this.build(matrices);
    }
  }

  /** Gives every leaf a new slot, in a new tree unless there are few of them. */
  public build(matrices: Float32Array): void {
    this._isFlat = false;
    this._passCount = 0;

    if (this.size <= minTreeSize) {
      this.layOutLoose(matrices);
      return;
    }

    this.sortLeaves(matrices);
    this.layOutTree(matrices);
  }

  /** Copies the box of an ID into `target`; returns whether it has one. */
  public readBoxAt(id: number, target: Box3): boolean {
    return this.has(id) && readBox(this.nodes.levels[0], this._slotById[id], target);
  }

  private allocate(capacity: number): void {
    const spare = Math.max(minTreeSize, capacity >> 2);
    const treeNodes = Math.max(1, Math.ceil(capacity / nodeWidth));
    const slotNodes = treeNodes + Math.ceil(spare / nodeWidth) + 1;

    this.ids = new Uint32Array(slotNodes * nodeWidth);
    this.states = new Uint8Array(slotNodes * nodeWidth);
    this._slotById = new Uint32Array(capacity).fill(missing);
    this._isVisible = new Uint8Array(capacity);
    this._changes = new ChangeList(capacity);
    this._homes = new Float32Array(treeNodes * 4);
    this.nodes.allocate(slotNodes, treeNodes);
    this.resetSlots();
    this.size = 0;
  }

  /** Counts a pass; many changes restart the calm passes that lead to a new tree. */
  private countPass(changeCount: number): void {
    this._passCount++;

    if (!this._isFlat) return;

    this._calmPasses = changeCount > this.size >> 4 ? 0 : this._calmPasses + 1;
  }

  /** Following the list costs a cache miss per ID, so with many changes the slots are visited in order instead. */
  private applyChanges(matrices: Float32Array, changeCount: number): void {
    if (changeCount > this.size >> 2) {
      this.updateEverySlot(matrices);
      this._changes.clear();
    } else {
      this.updateListedSlots(matrices);
    }
  }

  /** Turns the list of changed IDs into a list of their slots, in place. */
  private updateListedSlots(matrices: Float32Array): void {
    const changes = this._changes;
    const slots = changes.ids;
    const flags = changes.flags;
    const slotById = this._slotById;
    let count = 0;

    for (let i = 0, l = changes.count; i < l; i++) {
      const id = slots[i];
      const slot = slotById[id];

      flags[id] = 0;
      if (slot === missing) continue;
      slots[count++] = slot;
    }

    changes.count = 0;
    this._leaves.writeBoxes(matrices, this.nodes.levels[0], this.ids, slots, 0, count, null);
    this.updateNodesOf(slots, count);
  }

  private updateNodesOf(slots: Uint32Array, count: number): void {
    const treeSlots = this.treeSlots;

    if (treeSlots === 0) return;

    const nodes = this.nodes;
    const leafBoxes = nodes.levels[0];
    const nodeBoxes = nodes.levels[1];

    for (let i = 0; i < count; i++) {
      const slot = slots[i];

      if (slot >= treeSlots || containsBox(nodeBoxes, slot >> nodeWidthBits, leafBoxes, slot)) continue;

      nodes.markDirty(slot);
      if (this.isStray(slot)) {
        this.makeLoose(slot);
      }
    }
  }

  private updateEverySlot(matrices: Float32Array): void {
    const leaves = this._leaves;
    const boxes = this.nodes.levels[0];
    const ids = this.ids;
    const flags = this._changes.flags;
    const treeSlots = this.treeSlots;

    leaves.writeBoxes(matrices, boxes, ids, null, treeSlots, treeSlots + this.looseCount, flags);

    if (treeSlots === 0) return;

    leaves.writeBoxes(matrices, boxes, ids, null, 0, this.treeSize, flags);
    this.nodes.refitAll();
    this.makeStraysLoose();
  }

  /**
   * Makes the instances that left their node loose. Skips the nodes whose bounds stay close to their home on every axis: a point farther
   * than `reach * sqrt(3)` is farther than `reach` on one of them.
   */
  private makeStraysLoose(): void {
    const homes = this._homes;
    const bounds = this.nodes.levels[1];

    for (let node = 0, l = this.treeSlots >> nodeWidthBits; node < l; node++) {
      const box = getBoxOffset(node);
      const home = node * 4;
      const reach = Math.sqrt(homes[home + 3] / 3);

      if (staysWithin(bounds, box, homes[home], reach) && staysWithin(bounds, box + nodeWidth * 2, homes[home + 1], reach)
        && staysWithin(bounds, box + nodeWidth * 4, homes[home + 2], reach)) continue;

      this.makeNodeStraysLoose(node * nodeWidth);
    }
  }

  private makeNodeStraysLoose(start: number): void {
    const ids = this.ids;

    for (let slot = start, end = start + nodeWidth; slot < end; slot++) {
      if (ids[slot] !== missing && this.isStray(slot)) {
        this.makeLoose(slot);
      }
    }
  }

  private isStray(slot: number): boolean {
    const boxes = this.nodes.levels[0];
    const homes = this._homes;
    const box = getBoxOffset(slot);
    const home = (slot >> nodeWidthBits) * 4;
    const x = (boxes[box] + boxes[box + nodeWidth]) * 0.5 - homes[home];
    const y = (boxes[box + nodeWidth * 2] + boxes[box + nodeWidth * 3]) * 0.5 - homes[home + 1];
    const z = (boxes[box + nodeWidth * 4] + boxes[box + nodeWidth * 5]) * 0.5 - homes[home + 2];

    return x * x + y * y + z * z > homes[home + 3];
  }

  /** Moves a leaf out of the tree while there are free slots. */
  private makeLoose(slot: number): void {
    const target = this.treeSlots + this.looseCount;

    if (target === this.ids.length) return;

    copyBox(this.nodes.levels[0], slot, target);
    this.appendLoose(this.ids[slot]);
    this.vacate(slot);
  }

  private appendLoose(id: number): void {
    const slot = this.treeSlots + this.looseCount++;

    this.ids[slot] = id;
    this.states[slot] = this._isVisible[id] === 1 ? visibleState : hiddenState;
    this._slotById[id] = slot;
  }

  /** Fills the slot with the last loose leaf. */
  private removeLoose(slot: number): void {
    const last = this.treeSlots + --this.looseCount;

    if (slot === last) return;

    const id = this.ids[last];

    copyBox(this.nodes.levels[0], last, slot);
    this.ids[slot] = id;
    this.states[slot] = this.states[last];
    this._slotById[id] = slot;
  }

  private vacate(slot: number): void {
    const states = this.states;

    if (states[slot] === visibleState) {
      this.unseenCount++;
    }

    states[slot] = vacantState;
    this.ids[slot] = missing;
    writeEmptyBox(this.nodes.levels[0], slot);
    this.nodes.markDirty(slot);
  }

  private resetSlots(): void {
    this.treeSlots = 0;
    this.treeSize = 0;
    this.looseCount = 0;
    this.unseenCount = 0;
    this._pendingCount = 0;
    this._calmPasses = 0;
    this._changes.clear();
    this.nodes.build(0);
  }

  /** Gives the tree up: every leaf becomes loose. */
  private flatten(matrices: Float32Array): void {
    this.layOutLoose(matrices);
    this._isFlat = true;
  }

  private layOutLoose(matrices: Float32Array): void {
    const slotById = this._slotById;

    this.resetSlots();

    for (let id = 0, l = slotById.length; id < l; id++) {
      if (slotById[id] === missing) continue;
      this.appendLoose(id);
    }

    this._leaves.writeBoxes(matrices, this.nodes.levels[0], this.ids, null, 0, this.looseCount, null);
  }

  /** Writes every ID into `ids`, along a Morton curve through the instance positions; one scale for every axis keeps its cells cubic. */
  // eslint-disable-next-line max-lines-per-function, complexity -- hot path: runs per instance in builds, with the bounds in locals
  private sortLeaves(matrices: Float32Array): void {
    const slotById = this._slotById;

    prepareRadixSort(this.size);

    const ids = sortIds;
    const codes = sortDepthBits;
    let count = 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (let id = 0, l = slotById.length; id < l; id++) {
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

    const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
    const scale = extent > 0 ? 1023 / extent : 0;

    for (let i = 0; i < count; i++) {
      const offset = ids[i] * 12;

      codes[i] = getMortonCode((matrices[offset + 3] - minX) * scale, (matrices[offset + 7] - minY) * scale, (matrices[offset + 11] - minZ) * scale);
    }

    radixSort(this.ids, count, false);
  }

  /** Makes the sorted `ids` the leaves of a tree. */
  private layOutTree(matrices: Float32Array): void {
    const size = this.size;
    const nodes = Math.ceil(size / nodeWidth);

    this.resetSlots();
    this.treeSize = size;
    this.treeSlots = nodes * nodeWidth;
    this.assignTreeSlots(size);
    this._leaves.writeBoxes(matrices, this.nodes.levels[0], this.ids, null, 0, size, null);

    for (let slot = size, end = this.treeSlots; slot < end; slot++) {
      this.states[slot] = vacantState;
      this.vacate(slot);
    }

    this.nodes.build(nodes);
    this.writeHomes(nodes);
  }

  private assignTreeSlots(size: number): void {
    const ids = this.ids;
    const states = this.states;
    const slotById = this._slotById;
    const isVisible = this._isVisible;
    let visibleCount = 0;

    for (let slot = 0; slot < size; slot++) {
      const id = ids[slot];
      const visible = isVisible[id];

      slotById[id] = slot;
      states[slot] = hiddenState | visible;
      visibleCount += visible;
    }

    this.unseenCount = size - visibleCount;
  }

  private writeHomes(nodes: number): void {
    const homes = this._homes;
    const bounds = this.nodes.levels[1];

    for (let node = 0; node < nodes; node++) {
      const box = getBoxOffset(node);
      const home = node * 4;
      const halfX = (bounds[box + nodeWidth] - bounds[box]) * 0.5;
      const halfY = (bounds[box + nodeWidth * 3] - bounds[box + nodeWidth * 2]) * 0.5;
      const halfZ = (bounds[box + nodeWidth * 5] - bounds[box + nodeWidth * 4]) * 0.5;

      homes[home] = bounds[box] + halfX;
      homes[home + 1] = bounds[box + nodeWidth * 2] + halfY;
      homes[home + 2] = bounds[box + nodeWidth * 4] + halfZ;
      homes[home + 3] = (halfX * halfX + halfY * halfY + halfZ * halfZ) * leaveFactorSq;
    }
  }
}

function staysWithin(bounds: Float32Array, axis: number, center: number, reach: number): boolean {
  return bounds[axis] >= center - reach && bounds[axis + nodeWidth] <= center + reach;
}
