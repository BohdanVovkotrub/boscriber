import { WebGpuInferenceError } from './inferenceError.js';

/** Runs each prepared segment once, retrying only the failed segment on WASM. */
export async function runSegmentsWithFallback(segments, initialDevice, runSegment, loadWasm, onFallback = () => {}) {
  let device = initialDevice;
  const results = [];

  for (const [index, segment] of segments.entries()) {
    try {
      results.push(await runSegment(segment, device, index));
    } catch (error) {
      if (device !== 'webgpu' || !(error instanceof WebGpuInferenceError)) throw error;
      onFallback(index, error);
      await loadWasm();
      device = 'wasm';
      results.push(await runSegment(segment, device, index));
    }
  }

  return results;
}
