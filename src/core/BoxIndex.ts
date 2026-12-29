import type { Box3 } from 'three';
import { containsBox, nodeWidth, nodeWidthBits, readBox } from '../utils/boxNodes.js';
import { getHomeDistanceSq, staysHome } from '../utils/nodeHomes.js';
import { BoxBuild } from './BoxBuild.js';
import { BoxSlots, minTreeSize, missing } from './BoxSlots.js';
import { ChangeList } from './ChangeList.js';
import type { LeafBounds } from './LeafBounds.js';

/** Slot of an ID that gets one at the next build. */
const pending = 0xfffffffe;
/** Up to this many times the distance from which leaves are too far (squared), one left in small steps, and will leave the next node too. */
const stepFactorSq = 2 ** 2;
/** Passes a tree must last to be worth building. */
const minTreeLifetime = 90;
/** Consecutive passes with few changes before a tree is built again, doubled whenever it does not last. */
const minCalmPasses = 60;
const maxCalmPasses = 3840;
/** Loose leaves that are worth nodes of their own. */
const minGroupSize = 64;
/** An instance that leaves a group made up to this many passes ago, or twice as many, moves too often to be grouped again. */
const youngPassCount = 60;

/**
 * Keeps the leaves of the instances in `slots`: which ones are in the tree, and when there is a new one. Changes are recorded, and applied
 * by `refresh`.
 *
 * Instances that move too far from their node would stretch the boxes above it, so they become loose, as those added since the tree was
 * built. When there are enough of them, they get nodes of their own at the end of the tree.
 */
export class BoxIndex {
  /** Leaves in the index. */
  public size = 0;
  public slots: BoxSlots;
  private readonly _leaves: LeafBounds;
  private _isVisible = new Uint8Array(0);
  private _changes = new ChangeList(0);
  /** The next tree, created by the first one that is built over several passes. */
  private _build: BoxBuild | null = null;
  private _pendingCount = 0;
  /** Whether the tree was given up because instances kept leaving it. */
  private _isFlat = false;
  /** Passes since the tree was built, or its build started. */
  private _passCount = 0;
  private _calmPasses = 0;
  private _neededCalmPasses = minCalmPasses / 2;
  /** Whether the last pass had many changes. */
  private _wasBusy = false;
  /** Loose leaves to group at the end of the last refresh. */
  private _calmCount = 0;
  /** Slots from which groups are young, now and from the next change on. */
  private _youngSlots = 0;
  private _nextYoungSlots = 0;

  public constructor(leaves: LeafBounds, capacity: number) {
    this._leaves = leaves;
    this.slots = new BoxSlots(leaves.margin, capacity);
    this.allocate(capacity);
  }

  public get capacity(): number { return this._isVisible.length; }

  private get isBuilding(): boolean { return this._build !== null && this._build.isRunning; }

  public has(id: number): boolean {
    return id < this._isVisible.length && this.slots.slotById[id] !== missing;
  }

  /** Adds an ID to the next build, which must follow. */
  public addPending(id: number, visible: boolean): void {
    this._isVisible[id] = visible ? 1 : 0;
    this.slots.slotById[id] = pending;
    this._pendingCount++;
    this.size++;
    this.cancelBuild();
  }

  public insert(id: number, visible: boolean): void {
    if (this.has(id)) {
      this.setVisible(id, visible);
      this.move(id);
      return;
    }

    if (this.slots.isFull && !this.dissolveSparseGroups()) {
      this.addPending(id, visible);
      return;
    }

    this._isVisible[id] = visible ? 1 : 0;
    this.size++;
    this.slots.appendLoose(id, this._isVisible[id]);
    this._changes.mark(id);
  }

  public delete(id: number): void {
    if (!this.has(id)) return;

    this.size--;

    if (this.slots.slotById[id] === pending) {
      this.slots.slotById[id] = missing;
      this._pendingCount--;
      return;
    }

    this.slots.remove(id);
    this.recordForBuild(id);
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

    this._isVisible[id] = isVisible;

    if (this.slots.slotById[id] === pending) return;

    this.slots.setVisible(id, isVisible);
    this.recordForBuild(id);
  }

  public clear(): void {
    this.slots.reset();
    this.slots.slotById.fill(missing);
    this.size = 0;
    this._neededCalmPasses = minCalmPasses / 2;
    this.restart(false);
  }

  /** Changes the capacity. The leaves get new slots at the next refresh. */
  public resize(capacity: number): void {
    const slotById = this.slots.slotById;
    const isVisible = this._isVisible;

    this.slots = new BoxSlots(this._leaves.margin, capacity);
    this.allocate(capacity);

    for (let id = 0, l = Math.min(capacity, slotById.length); id < l; id++) {
      if (slotById[id] === missing) continue;
      this.addPending(id, isVisible[id] === 1);
    }
  }

  /** Applies the recorded changes before a selection or query, and does the share of a pass of the build in progress. */
  public startPass(matrices: Float32Array): void {
    const changeCount = this._changes.count;
    const isBusy = changeCount > this.size >> 6;
    // The pass of a batch of moves is long enough already, unless every pass has one.
    const isPaused = isBusy && !this._wasBusy;

    this._wasBusy = isBusy;
    this.countPass(changeCount);

    if (this._build !== null && this._build.isDone && !isPaused) {
      this.takeOver(this._build);
    }

    const treeSlots = this.slots.treeSlots;

    this.refresh(matrices);

    // So is the pass that makes a group.
    if (!isPaused && this.slots.treeSlots === treeSlots) {
      this.advanceBuild(matrices);
    }
  }

  /** Applies the recorded changes. */
  public refresh(matrices: Float32Array): void {
    const changeCount = this._changes.count;

    if (this._pendingCount > 0) {
      this.build(matrices);
      return;
    }

    if (changeCount > 0) {
      this.applyChanges(matrices, changeCount);
    }

    if (this._isFlat) {
      this.leaveFlat(matrices);
    } else {
      this.arrangeLoose(matrices);
    }

    this.slots.nodes.refitDirty();
  }

  /** Gives every leaf a new slot at once, in a new tree unless there are few of them. */
  public build(matrices: Float32Array): void {
    if (this.size <= minTreeSize) {
      this.layOutLoose(matrices);
    } else {
      this.slots.buildTree(matrices, this._leaves, this._isVisible, this.size);
    }

    this.restart(false);
  }

  /** Copies the box of an ID into `target`; returns whether it has one. */
  public readBoxAt(id: number, target: Box3): boolean {
    return this.has(id) && readBox(this.slots.nodes.levels[0], this.slots.slotById[id], target);
  }

  private allocate(capacity: number): void {
    this._isVisible = new Uint8Array(capacity);
    this._changes = new ChangeList(capacity);
    this._build = null;
    this.size = 0;
    this.restart(false);
  }

  /** Counts from the start again, after every leaf got a new slot. */
  private restart(isFlat: boolean): void {
    this._isFlat = isFlat;
    this._changes.clear();
    this._pendingCount = 0;
    this._passCount = 0;
    this._calmPasses = 0;
    this.markGroupsYoung();
    this.cancelBuild();
  }

  private markGroupsYoung(): void {
    this._calmCount = 0;
    this._youngSlots = this.slots.builtSlots;
    this._nextYoungSlots = this.slots.builtSlots;
  }

  private cancelBuild(): void {
    if (this._build !== null) {
      this._build.isRunning = false;
    }
  }

  private advanceBuild(matrices: Float32Array): void {
    const build = this._build;

    if (build === null || !build.isRunning || build.isDone) return;

    build.advance(matrices, this._leaves, this.slots, this._isVisible);

    // The new tree would not last either, nor have slots for all of them.
    if (build.leftCount > this.size >> 2) {
      this.flatten(matrices);
    }
  }

  private recordForBuild(id: number): void {
    if (this._build !== null && this._build.isRunning) {
      this._build.changes.mark(id);
    }
  }

  /** Counts a pass; many changes restart the calm passes that lead to a new tree. */
  private countPass(changeCount: number): void {
    this._passCount++;

    if (this._build !== null) {
      this._build.passCount++;
    }

    if (this._passCount % youngPassCount === 0) {
      this._youngSlots = this._nextYoungSlots;
      this._nextYoungSlots = this.slots.treeSlots;
    }

    if (!this._isFlat) return;

    this._calmPasses++;

    if (changeCount > this.size >> 4) {
      this._calmPasses = 0;
      this.cancelBuild();
    }
  }

  /** Following the list costs a cache miss per ID, so with many changes the slots are visited in order instead. */
  private applyChanges(matrices: Float32Array, changeCount: number): void {
    const ids = this._changes.ids;

    if (this.isBuilding) {
      for (let i = 0; i < changeCount; i++) {
        this.recordForBuild(ids[i]);
      }
    }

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
    const changedSlots = changes.ids;
    const flags = changes.flags;
    const slots = this.slots;
    const slotById = slots.slotById;
    let count = 0;

    for (let i = 0, l = changes.count; i < l; i++) {
      const id = changedSlots[i];
      const slot = slotById[id];

      flags[id] = 0;
      if (slot === missing) continue;
      changedSlots[count++] = slot;
    }

    changes.count = 0;
    this._leaves.writeBoxes(matrices, slots.nodes.levels[0], slots.ids, changedSlots, 0, count, null);
    this.updateNodesOf(changedSlots, count);
  }

  private updateNodesOf(changedSlots: Uint32Array, count: number): void {
    const treeSlots = this.slots.treeSlots;

    if (treeSlots === 0) return;

    const nodes = this.slots.nodes;
    const leafBoxes = nodes.levels[0];
    const nodeBoxes = nodes.levels[1];

    for (let i = 0; i < count; i++) {
      const slot = changedSlots[i];

      if (slot >= treeSlots || containsBox(nodeBoxes, slot >> nodeWidthBits, leafBoxes, slot)) continue;

      if (!this.leaveHome(slot)) {
        nodes.markStretched(slot);
      }
    }
  }

  private updateEverySlot(matrices: Float32Array): void {
    const leaves = this._leaves;
    const slots = this.slots;
    const boxes = slots.nodes.levels[0];
    const ids = slots.ids;
    const flags = this._changes.flags;
    const treeSlots = slots.treeSlots;

    leaves.writeBoxes(matrices, boxes, ids, null, treeSlots, treeSlots + slots.looseCount, flags);

    if (treeSlots === 0) return;

    leaves.writeBoxes(matrices, boxes, ids, null, 0, slots.treeSize, flags);
    slots.nodes.refitAll();
    this.makeStraysLoose();
  }

  private makeStraysLoose(): void {
    const slots = this.slots;
    const homes = slots.homes;
    const nodeBoxes = slots.nodes.levels[1];

    for (let node = 0, l = slots.treeSlots >> nodeWidthBits; node < l; node++) {
      if (staysHome(homes, nodeBoxes, node)) continue;
      this.makeNodeStraysLoose(node * nodeWidth);
    }
  }

  private makeNodeStraysLoose(start: number): void {
    const ids = this.slots.ids;

    for (let slot = start, end = start + nodeWidth; slot < end; slot++) {
      if (ids[slot] !== missing) {
        this.leaveHome(slot);
      }
    }
  }

  /** Makes a leaf loose when it is too far from its node; returns whether it did. */
  private leaveHome(slot: number): boolean {
    const slots = this.slots;
    const distanceSq = getHomeDistanceSq(slots.homes, slots.nodes.levels[0], slot);

    return distanceSq > 1 && slots.makeLoose(slot, slot >= this._youngSlots || distanceSq < stepFactorSq);
  }

  /** Starts a new tree once there were few changes for a while. */
  private leaveFlat(matrices: Float32Array): void {
    if (this._build !== null && this._build.isRunning) {
      this.checkBuild(this._build);
      return;
    }

    if (this._calmPasses <= this._neededCalmPasses) return;

    if (this.size <= minTreeSize) {
      this.build(matrices);
    } else {
      this.startBuild();
    }
  }

  /** Gives up a tree that would not last: too many instances have moved already. */
  private checkBuild(build: BoxBuild): void {
    if (build.changes.count <= this.size >> 2) return;

    this.waitLonger();
    this.cancelBuild();
  }

  private waitLonger(): void {
    this._calmPasses = 0;
    this._neededCalmPasses = Math.min(this._neededCalmPasses * 2, maxCalmPasses);
  }

  /** Decides what happens to the leaves added since the tree was built. */
  private arrangeLoose(matrices: Float32Array): void {
    const slots = this.slots;
    const limit = Math.max(minTreeSize, this.size >> 2);
    const isWorn = slots.treeSlots > 0 && this._passCount >= minTreeLifetime;
    // A build takes a while: with groups, whose number grows, it starts at two thirds of the limit.
    const expectedSlots = isWorn ? (slots.addedSlots - slots.restlessCount) / 2 : 0;
    const isCrowded = slots.addedSlots + expectedSlots > limit;

    if (isCrowded && !this.isBuilding && !this.dissolveSparseGroups()) {
      this.renewTree(matrices, isWorn);
    }

    const calmCount = slots.looseCount - slots.restlessCount;
    const isGrowing = calmCount - this._calmCount >= minGroupSize;

    this._calmCount = calmCount;

    // Groups are made in the pass after a batch of moves, which is long enough already.
    if (slots.treeSlots > 0 && slots.hasRoomForGroup && calmCount >= minGroupSize && !isGrowing) {
      // The list of changes is empty here.
      slots.groupLoose(matrices, this._leaves, this._isVisible, this._changes.ids);
      this._calmCount = 0;
    }
  }

  private dissolveSparseGroups(): boolean {
    const isDissolved = this.slots.dissolveSparseGroups();

    if (isDissolved) {
      this.markGroupsYoung();
    }

    return isDissolved;
  }

  private renewTree(matrices: Float32Array, isWorn: boolean): void {
    if (isWorn) {
      this._neededCalmPasses = minCalmPasses / 2;
      this.startBuild();
    } else if (this.slots.treeSlots > 0) {
      this.flatten(matrices);
    } else {
      this.build(matrices);
    }
  }

  private startBuild(): void {
    this._build ??= new BoxBuild(this._leaves.margin, this.capacity);
    this._build.start();
  }

  /** Replaces the leaves with those of a complete build, and updates the ones that changed since it started. */
  private takeOver(build: BoxBuild): void {
    const previous = this.slots;
    const changedIds = build.changes.ids;

    this.slots = build.slots;
    build.slots = previous;

    for (let i = 0, l = build.changes.count; i < l; i++) {
      this.updateFrom(previous, changedIds[i]);
      this._changes.mark(changedIds[i]);
    }

    this._isFlat = false;
    this._passCount = build.passCount;
    this._calmPasses = 0;
    this.markGroupsYoung();
    this.cancelBuild();
  }

  /** Adds, removes, shows or hides an ID as in the previous slots. */
  private updateFrom(previous: BoxSlots, id: number): void {
    const slots = this.slots;
    const isPresent = slots.slotById[id] !== missing;

    if (previous.slotById[id] === missing) {
      if (isPresent) {
        slots.remove(id);
      }
    } else if (isPresent) {
      slots.setVisible(id, this._isVisible[id]);
    } else {
      slots.appendLoose(id, this._isVisible[id]);
    }
  }

  /** Gives the tree up: every leaf becomes loose. */
  private flatten(matrices: Float32Array): void {
    this.layOutLoose(matrices);
    this.waitLonger();
    this.restart(true);
  }

  private layOutLoose(matrices: Float32Array): void {
    const slots = this.slots;
    const slotById = slots.slotById;
    const isVisible = this._isVisible;

    slots.reset();

    for (let id = 0, l = slotById.length; id < l; id++) {
      if (slotById[id] === missing) continue;
      slots.appendLoose(id, isVisible[id]);
    }

    this._leaves.writeBoxes(matrices, slots.nodes.levels[0], slots.ids, null, 0, slots.looseCount, null);
  }
}
