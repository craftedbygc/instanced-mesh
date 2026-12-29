import { nodeSize, nodeWidth, nodeWidthBits, writeEmptyBox, writeNodeBox } from '../utils/boxNodes.js';

/** Changes of a node: its box can be too large, or too small. */
const shrunk = 1;
const stretched = 2;
/** Nodes whose boxes are too large that are refitted at once: it only makes queries faster. */
const maxShrunkNodes = 512;

/** Boxes of the leaves of a tree and of its nodes, level by level: every eight nodes in a row form a parent, without links. */
export class BoxNodes {
  /** Boxes of the leaf slots, then of the nodes of each level. */
  public readonly levels: Float32Array[] = [];
  /** Levels in use, 0 without a tree. The last one holds the root in its first slots. */
  public depth = 0;
  private readonly _margin: number;
  /** Nodes whose boxes changed, per level. */
  private readonly _isDirty: Uint8Array[] = [];
  private _hasDirtyNodes = false;
  private _leafNodes = 0;

  /**
   * @param margin Expansion of the nodes of leaves: instances that move less than it change no node.
   * @param leafNodes Largest number of nodes of leaves.
   */
  public constructor(margin: number, leafNodes: number) {
    this._margin = margin;

    const levels = this.levels;
    const isDirty = this._isDirty;
    let nodes = leafNodes;

    levels.push(new Float32Array(nodes * nodeSize));
    isDirty.push(new Uint8Array(nodes));

    while (nodes > 1) {
      nodes = Math.ceil(nodes / nodeWidth);
      levels.push(new Float32Array(nodes * nodeSize));
      isDirty.push(new Uint8Array(nodes));
    }
  }

  /** Starts a tree over the first `leafNodes` nodes of slots, whose boxes are written; 0 for no tree. */
  public build(leafNodes: number): void {
    this.layOut(leafNodes);
    this.refitAll();
  }

  /** Sets the depth, and empties the slots after the last node of each level. The boxes of the nodes are written next. */
  public layOut(leafNodes: number): void {
    let nodes = leafNodes;

    this._leafNodes = leafNodes;
    this.depth = leafNodes > 0 ? 1 : 0;

    while (nodes > 1) {
      const parents = Math.ceil(nodes / nodeWidth);

      for (let slot = nodes, end = parents * nodeWidth; slot < end; slot++) {
        writeEmptyBox(this.levels[this.depth], slot);
      }

      this.depth++;
      nodes = parents;
    }
  }

  /** Writes the boxes of some nodes of leaves. */
  public refitLeafNodes(start: number, end: number): void {
    for (let node = start; node < end; node++) {
      this.refitNode(1, node);
    }
  }

  /** Adds nodes of leaves at the end of the tree, or removes them. The next `refitDirty` updates the nodes above. */
  public resize(leafNodes: number): void {
    const isDirty = this._isDirty[0];

    isDirty.fill(stretched, Math.min(this._leafNodes, leafNodes - 1), leafNodes);
    // A tree that gets deeper has no box for the first nodes in its new level.
    isDirty[0] = stretched;
    this._hasDirtyNodes = true;
    this.layOut(leafNodes);
  }

  /** Marks the node of a leaf slot that moved out of its box. */
  public markStretched(slot: number): void {
    this._isDirty[0][slot >> nodeWidthBits] = stretched;
    this._hasDirtyNodes = true;
  }

  /** Marks the node of a leaf slot that was emptied. */
  public markShrunk(slot: number): void {
    this._isDirty[0][slot >> nodeWidthBits] |= shrunk;
    this._hasDirtyNodes = true;
  }

  public refitAll(): void {
    this.refitLeafNodes(0, this.depth > 1 ? this._leafNodes : 0);
    this.refitUpperNodes();
  }

  /** Writes the boxes of every node above the nodes of leaves. */
  public refitUpperNodes(): void {
    const isDirty = this._isDirty;
    let nodes = Math.ceil(this._leafNodes / nodeWidth);

    for (let level = 2, l = this.depth; level < l; level++) {
      for (let node = 0; node < nodes; node++) {
        this.refitNode(level, node);
      }

      nodes = Math.ceil(nodes / nodeWidth);
    }

    for (let level = 0, l = isDirty.length; level < l; level++) {
      isDirty[level].fill(0);
    }

    this._hasDirtyNodes = false;
  }

  /** Refits the changed nodes, except those whose boxes are too large when there are many: they are left to the next calls. */
  public refitDirty(): void {
    if (!this._hasDirtyNodes) return;

    let nodes = this._leafNodes;

    this._hasDirtyNodes = this.refitDirtyLevel(1, nodes);

    for (let level = 2, l = this.depth; level < l; level++) {
      nodes = Math.ceil(nodes / nodeWidth);
      this.refitDirtyLevel(level, nodes);
    }
  }

  /** Returns whether there are nodes left. */
  private refitDirtyLevel(level: number, nodes: number): boolean {
    const isDirty = this._isDirty[level - 1];
    const isParentDirty = this._isDirty[level];
    let shrunkCount = 0;

    for (let node = 0; node < nodes; node++) {
      if (isDirty[node] === 0) continue;
      if (isDirty[node] === shrunk && shrunkCount++ >= maxShrunkNodes) continue;

      isDirty[node] = 0;
      isParentDirty[node >> nodeWidthBits] = stretched;
      this.refitNode(level, node);
    }

    return shrunkCount > maxShrunkNodes;
  }

  private refitNode(level: number, node: number): void {
    const levels = this.levels;

    writeNodeBox(levels[level - 1], node, levels[level], level === 1 ? this._margin : 0);
  }
}
