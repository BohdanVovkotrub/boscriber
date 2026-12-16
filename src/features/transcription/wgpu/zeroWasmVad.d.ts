export interface ZeroWasmVadSegment {
  startSec: number;
  endSec: number;
  startSample: number;
  endSample: number;
}

export function segmentSpeechZeroWasm(
  pcm16k: Float32Array,
  options?: {
    sampleRate?: number;
    maxSegmentSec?: number;
    maxMergeGapSec?: number;
  },
): {
  segments: ZeroWasmVadSegment[];
  frameScores: Float32Array;
  noiseFloor: number;
}
