import { GPUTimer } from 'three/webgpu';
import type { WebGPURenderer } from 'three/webgpu';

/**
 * Returns a function that calls `render` and writes the GPU time of its passes where stats-gl 4.2.3 reads it: `renderer.info.render.timestamp`
 * and `renderer.info.compute.timestamp`, which three.js no longer writes since r188.
 */
export function timeRender(renderer: WebGPURenderer, render: () => void): () => void {
  const timer = new GPUTimer(renderer);
  const { render: renderInfo, compute: computeInfo } = renderer.info as unknown as Record<'render' | 'compute', { timestamp: number }>;
  renderInfo.timestamp = 0;
  computeInfo.timestamp = 0;
  return () => {
    timer.begin();
    render();
    void timer.end().then((time) => {
      if (time !== null) renderInfo.timestamp = time.delta;
    });
  };
}
