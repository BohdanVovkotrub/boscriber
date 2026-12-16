export interface EnergyVadOptions {
  sampleRate?: number;
  frameSamples?: number;
  minRmsThreshold?: number;
  noiseMultiplier?: number;
  adaptationRate?: number;
  minZcr?: number;
  maxZcr?: number;
  speechAttackFrames?: number;
  preSpeechPadMs?: number;
  minSpeechMs?: number;
  redemptionMs?: number;
}

export type EnergyVadEvent =
  | { type: 'speech-start' }
  | { type: 'speech-end'; audio: Float32Array }
  | { type: 'misfire' };

export interface EnergyVadFrameResult {
  rms: number;
  zcr: number;
  threshold: number;
  isSpeechFrame: boolean;
  speaking: boolean;
  event: EnergyVadEvent | null;
}

export interface AdaptiveEnergyVad {
  processFrame(frame: Float32Array): EnergyVadFrameResult;
  flush(): EnergyVadEvent | null;
  reset(): void;
  getNoiseFloor(): number;
}

export const DEFAULT_ENERGY_VAD_OPTIONS: Required<EnergyVadOptions>;

export function computeZeroCrossingRate(samples: Float32Array): number;
export function createAdaptiveEnergyVad(options?: EnergyVadOptions): AdaptiveEnergyVad;
