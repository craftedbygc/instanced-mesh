import { nodeObject } from 'three/tsl';
import type { Node } from 'three/webgpu';
import { VarNode } from 'three/webgpu';

/** Variable whose assignments three.js never removes as dead code. */
class LiveVarNode extends VarNode<unknown, Node> {
  public override isDeadCode(): boolean {
    return false;
  }
}

/**
 * As `toVar`, for a variable assigned in a branch and read only to assign a value of the fragment stage, such as `normalLocal`. three.js
 * 0.188.0 analyzes the position before the fragment stage, when nothing reads that value yet, and drops the assignments in the branch.
 */
export function liveVar<TNodeType>(value: Node<TNodeType>): Node<TNodeType> {
  return nodeObject(new LiveVarNode(value)).toStack() as Node<TNodeType>;
}
