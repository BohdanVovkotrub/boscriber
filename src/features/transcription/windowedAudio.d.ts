export const DEFAULT_VIDEO_WINDOW_SECONDS: number;
export const MOBILE_VIDEO_WINDOW_SECONDS: number;
export const MOBILE_ASR_WORKER_RECYCLE_WINDOWS: number;
export const WINDOWED_AUDIO_MIN_DURATION_SECONDS: number;
export const WINDOWED_AUDIO_MIN_FILE_BYTES: number;

export function resolveStreamingWindowSeconds(platform?: string): number;

export function shouldRecycleAsrWorker(options?: {
  platform?: string;
  windowsProcessed?: number;
}): boolean;

export function computeWindowedGlobalProgress(options?: {
  windowStart?: number;
  windowEnd?: number;
  totalDuration?: number;
  localPercent?: number | null;
  previousProgress?: number | null;
}): number | null;

export function estimateConservativeRemainingSeconds(options?: {
  completedAudioSeconds?: number;
  totalAudioSeconds?: number;
  elapsedSeconds?: number;
}): number | null;

export interface ActiveWindowTimingSample {
  audioSeconds: number;
  wallSeconds: number;
  interruptedByHidden?: boolean;
}

export function estimateActiveWindowRemainingSeconds(options?: {
  samples?: ActiveWindowTimingSample[];
  completedAudioSeconds?: number;
  totalAudioSeconds?: number;
  maxSamples?: number;
}): number | null;

export function shouldUseWindowedAudioDecoding(options?: {
  durationSeconds?: number;
  fileSizeBytes?: number;
}): boolean;

export function concatByteChunks(chunks?: Array<Uint8Array | ArrayBufferView>): Uint8Array;

export function planNextWindowRange(options?: {
  cursorSeconds?: number;
  totalDurationSeconds?: number;
  windowSeconds?: number;
  minTailSeconds?: number;
}): {
  startSeconds: number;
  endSeconds: number;
  isFinalWindow: boolean;
};

export function splitTrailingBoundarySegments<T extends { start: number; end: number }>(
  segments: T[],
  options?: {
    windowDurationSeconds?: number;
    isFinalWindow?: boolean;
    boundaryMarginSeconds?: number;
    minAdvanceSeconds?: number;
  },
): {
  segmentsToTranscribe: T[];
  carryOverOffsetSeconds: number | null;
};

export function trimSampleToWindow(
  monoSamples: Float32Array,
  options?: {
    sampleTimestamp?: number;
    sampleRate?: number;
    windowStart?: number;
    windowEnd?: number;
  },
): Float32Array;

export function isFatalWasmMemoryError(message?: string): boolean;

export function humanizeProcessingError(
  message?: string,
  options?: { hasPartial?: boolean },
): string;
