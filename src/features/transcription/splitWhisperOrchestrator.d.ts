import type { SplitHiddenStateStore } from './splitHiddenStateStore.js';

export interface SplitInputSegment {
  id?: string;
  start: number;
  end: number;
  absoluteStart?: number;
  absoluteEnd?: number;
  audio: Float32Array;
}

export interface SplitDecodedSegment {
  start: number;
  end: number;
  text: string;
  language?: string;
}

export interface SplitEncoderSessionHandle {
  encodeSegment: (req: { segmentId: string; samples: Float32Array }) => Promise<{
    segmentId: string;
    dims: [number, number, number];
    byteLength: number;
    elapsedMs: number;
    storedInOpfs: boolean;
    fallbackBuffer?: ArrayBuffer;
  }>;
  dispose: () => Promise<void>;
}

export interface SplitDecoderSessionHandle {
  decodeSegment: (req: {
    segmentId: string;
    language: string | null;
    numBeams?: number;
    fallbackBuffer?: ArrayBuffer;
    fallbackDims?: [number, number, number];
    onTokenProgress?: (tokenCount: number) => void;
  }) => Promise<{
    segmentId: string;
    text: string;
    language?: string;
    elapsedMs: number;
  }>;
  dispose: () => Promise<void>;
}

export interface SplitTelemetry {
  segmentsTotal: number;
  segmentsDecoded: number;
  batchesExecuted: number;
  retries: number;
  encoderFallbacks: number;
  encoderWebGpuRecoveries: number;
  hiddenStateBytesTotal: number;
  encoderInitMs: number;
  encoderRunMs: number;
  encoderDisposeMs: number;
  decoderInitMs: number;
  decoderRunMs: number;
  decoderDisposeMs: number;
}

export function runSplitWhisperOrchestrator(options: {
  segments: SplitInputSegment[];
  totalAudioSeconds: number;
  initialCompletedAudioSeconds?: number;
  initialProgress?: number | null;
  language?: string | null;
  numBeams?: number;
  allowEncoderWasmFallback?: boolean;
  encoderWasmCooldownSegments?: number;
  maxConsecutiveWebGpuFailures?: number;
  sessionInitOomBackoffMs?: number[];
  maxBatchSegments?: number;
  encoderMaxSegmentsPerWorker?: number;
  maxBatchAudioSeconds?: number;
  store: SplitHiddenStateStore;
  createEncoderSession: (opts: {
    signal?: AbortSignal;
    onDownloadProgress?: (percent: number) => void;
    executionProviderOverride?: 'wasm' | 'webgpu';
  }) => Promise<SplitEncoderSessionHandle>;
  createDecoderSession: (opts: {
    signal?: AbortSignal;
    onDownloadProgress?: (percent: number) => void;
  }) => Promise<SplitDecoderSessionHandle>;
  signal?: AbortSignal;
  onProgress?: (percent: number, source?: 'model-download' | 'transcription') => void;
  onStatus?: (status: string) => void;
  onSegmentDecoded?: (segment: SplitDecodedSegment) => Promise<void> | void;
  onTrace?: (event: string, data?: Record<string, unknown>) => void;
}): Promise<{
  decodedSegments: SplitDecodedSegment[];
  lastProgress: number | null;
  telemetry: SplitTelemetry;
}>;
