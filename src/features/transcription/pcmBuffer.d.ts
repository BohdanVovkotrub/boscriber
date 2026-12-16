export interface PcmBuffer {
  append(chunk: Float32Array): number;
  getSampleCount(): number;
  getDurationSeconds(): number;
  toFloat32Array(): Float32Array;
  clear(): void;
}

export function createPcmBuffer(sampleRate?: number): PcmBuffer;
export function computeAudioRms(samples: Float32Array): number;
export function resampleLinear(samples: Float32Array, fromRate: number, toRate: number): Float32Array;
export function resampleSinc(
  samples: Float32Array,
  fromRate: number,
  toRate: number,
  lobes?: number,
): Float32Array;
