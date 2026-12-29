import type { Camera } from 'three';
import { ShadowNode } from 'three/webgpu';
import type { NodeRendererInternals, ShadowNodeInternals } from '../ThreeInternals.js';
import { patchMethod } from '../MethodPatcher.js';

let shadowPassCamera: Camera | null = null;

/** Records the camera of the draw that renders each shadow map, so shadow draws measure LOD levels from it. */
export function patchShadowPass(): void {
  patchMethod(ShadowNode.prototype as unknown as ShadowNodeInternals, 'updateShadow', (original) => function (this: ShadowNodeInternals, frame) {
    const previousCamera = shadowPassCamera;

    shadowPassCamera = frame.camera;

    try {
      original.call(this, frame);
    } finally {
      shadowPassCamera = previousCamera;
    }
  });
}

/** `null` outside shadow passes. */
export function getShadowPassCamera(renderer: NodeRendererInternals): Camera | null {
  return shadowPassCamera ?? getPreparedShadowPassCamera(renderer);
}

/** `renderer.prepare()` compiles shadow draws after `updateShadow` returned, so the camera comes from the draw that rendered the shadow map. */
function getPreparedShadowPassCamera(renderer: NodeRendererInternals): Camera | null {
  const pass = renderer._dryRun?.item?.pass;

  return pass?.overrideMaterial?.isShadowPassMaterial === true ? pass.parent?.camera ?? null : null;
}
