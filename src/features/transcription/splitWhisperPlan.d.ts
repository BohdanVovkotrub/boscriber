import type { ModelOption, SplitMobileProfile } from '../models/modelCatalog';

export const DEFAULT_SPLIT_MACRO_BATCH_MAX_SEGMENTS: number;
export const DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS: number;
export const DEFAULT_SPLIT_MAX_SINGLE_ARTIFACT_BYTES: number;

export function resolveSplitModelProfile(
  model: ModelOption | null | undefined,
  options?: { platform?: string; devicePreference?: string; webgpuAvailable?: boolean },
): SplitMobileProfile | null;

export function shouldUseSplitWhisperRunner(options?: {
  model?: ModelOption | null;
  platform?: string;
  mode?: 'file' | 'live' | 'rec';
  devicePreference?: string;
  webgpuAvailable?: boolean;
}): boolean;

export function isHybridGpuSplitProfile(profile: SplitMobileProfile | null | undefined): boolean;

export const SPLIT_GPU_CPU_FALLBACK_HINT: string;

export function appendCpuFallbackRecommendation(message?: string): string;

export function resolveAdaptiveDecoderBatchLimits(totalAudioSeconds?: number): {
  maxDecoderBatchSegments: number;
  maxDecoderBatchAudioSeconds: number;
};

export function resolveSplitStreamingWindowSeconds(fileDurationSeconds?: number): number;

export function planSplitMacroBatch<T extends { start?: number; end?: number }>(
  segments: T[],
  options?: {
    startIndex?: number;
    maxSegments?: number;
    maxAudioSeconds?: number;
  },
): {
  items: T[];
  nextIndex: number;
  batchAudioSeconds: number;
};

export function calculateSplitProgress(options?: {
  completedAudioSeconds?: number;
  batchAudioSeconds?: number;
  totalAudioSeconds?: number;
  phase?: 'encode' | 'decode';
  phaseFraction?: number;
  previousProgress?: number | null;
}): number | null;

export function encodeFloat32ToFloat16(input: Float32Array): Uint16Array;
export function decodeFloat16ToFloat32(input: Uint16Array): Float32Array;

export function isWebGpuRuntimeError(error: unknown): boolean;

export type SplitErrorKind = 'abort' | 'storage-quota' | 'session-init-oom' | 'inference-oom' | 'fatal';

export function classifySplitError(
  error: unknown,
  options?: { stage?: 'session-init' | 'inference' | 'storage' },
): {
  kind: SplitErrorKind;
  retryableWithSmallerBatch: boolean;
};
