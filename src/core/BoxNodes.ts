import { nodeSize, nodeWidth, nodeWidthBits, writeEmptyBox, writeNodeBox } from '../utils/boxNodes.js';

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

  /** @param margin Expansion of the nodes of leaves: instances that move less than it change no node. */
  public constructor(margin: number) {
    this._margin = margin;
  }

  /**
   * @param slotNodes Nodes of leaf slots, including the ones outside the tree.
   * @param treeNodes Largest number of them in the tree.
   */
  public allocate(slotNodes: number, treeNodes: number): void {
    const levels = this.levels;
    const isDirty = this._isDirty;
    let nodes = treeNodes;

    levels.length = 0;
    levels.push(new Float32Array(slotNodes * nodeSize));
    isDirty.length = 0;
    isDirty.push(new Uint8Array(treeNodes));

    while (nodes > 1) {
      nodes = Math.ceil(nodes / nodeWidth);
      levels.push(new Float32Array(nodes * nodeSize));
      isDirty.push(new Uint8Array(nodes));
    }
  }

  /** Starts a tree over the first `leafNodes` nodes of slots, whose boxes are written; 0 for no tree. */
  public build(leafNodes: number): void {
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

    this.refitAll();
  }

  /** Marks the node of a leaf slot changed. */
  public markDirty(slot: number): void {
    this._isDirty[0][slot >> nodeWidthBits] = 1;
    this._hasDirtyNodes = true;
  }

  public refitAll(): void {
    const isDirty = this._isDirty;
    let nodes = this._leafNodes;

    for (let level = 1, l = this.depth; level < l; level++) {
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

  public refitDirty(): void {
    if (!this._hasDirtyNodes) return;

    let nodes = this._leafNodes;

    for (let level = 1, l = this.depth; level < l; level++) {
      this.refitDirtyLevel(level, nodes);
      nodes = Math.ceil(nodes / nodeWidth);
    }

    this._isDirty[this.depth - 1][0] = 0;
    this._hasDirtyNodes = false;
  }

  private refitDirtyLevel(level: number, nodes: number): void {
    const isDirty = this._isDirty[level - 1];
    const isParentDirty = this._isDirty[level];

    for (let node = 0; node < nodes; node++) {
      if (isDirty[node] === 0) continue;

      isDirty[node] = 0;
      isParentDirty[node >> nodeWidthBits] = 1;
      this.refitNode(level, node);
    }
  }

  private refitNode(level: number, node: number): void {
    const levels = this.levels;

    writeNodeBox(levels[level - 1], node, levels[level], level === 1 ? this._margin : 0);
  }
}
