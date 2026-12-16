import type { WhisperDtype, WhisperDtypeConfig } from '../models/modelCatalog';
import type { AudioSegmentDiagnostic } from './audioDiagnostics';
import type { DevicePreference } from './inferenceDevice';
import type { PrecomputedVadResult } from './vad.worker';

export type WorkerRequest =
  | {
      type: 'load-model';
      modelId: string;
      repository: string;
      wasmDtype: WhisperDtypeConfig;
      webgpuDtype: Record<string, WhisperDtype>;
      webgpuFp16Dtype?: Record<string, WhisperDtype>;
      devicePreference: DevicePreference;
      debugLogging: boolean;
    }
  | { type: 'clear-cache'; debugLogging: boolean }
  | {
      type: 'transcribe';
      modelId: string;
      repository: string;
      wasmDtype: WhisperDtypeConfig;
      webgpuDtype: Record<string, WhisperDtype>;
      webgpuFp16Dtype?: Record<string, WhisperDtype>;
      devicePreference: DevicePreference;
      samples: Float32Array;
      sampleRate: number;
      language: string | null;
      chunkLengthSeconds: number;
      strideLengthSeconds: number;
      minSpeechChunkSeconds: number;
      precomputedVad: PrecomputedVadResult;
      timeOffsetSeconds?: number;
      windowDurationSeconds?: number;
      isFinalWindow?: boolean;
      numBeams?: number;
      debugLogging: boolean;
    }
  | {
      type: 'transcribe-live-segment';
      segmentId: number;
      utteranceId: number;
      isInterim: boolean;
      startSeconds: number;
      endSeconds: number;
      modelId: string;
      repository: string;
      wasmDtype: WhisperDtypeConfig;
      webgpuDtype: Record<string, WhisperDtype>;
      webgpuFp16Dtype?: Record<string, WhisperDtype>;
      devicePreference: DevicePreference;
      samples: Float32Array;
      sampleRate: number;
      language: string | null;
      chunkLengthSeconds: number;
      strideLengthSeconds: number;
      numBeams?: number;
      debugLogging: boolean;
    };

export type WorkerResponse =
  | { type: 'progress'; progress: number | null; status: string; file?: string }
  | { type: 'debug-log'; record: import('./asrDebug').AsrDebugEvent }
  | { type: 'segment-diagnostics'; vadSegments: AudioSegmentDiagnostic[]; inferenceSegments: AudioSegmentDiagnostic[] }
  | { type: 'model-ready'; modelId: string; device: 'webgpu' | 'wasm' }
  | {
      type: 'transcript-partial';
      segment: { start: number; end: number; text: string; language?: string };
      completedSegments: number;
      totalSegments: number;
      device: 'webgpu' | 'wasm';
    }
  | {
      type: 'transcript';
      text: string;
      device: 'webgpu' | 'wasm';
      segments?: Array<{ start: number; end: number; text: string; language?: string }>;
      nextWindowStartSeconds?: number | null;
    }
  | {
      type: 'live-transcript';
      segmentId: number;
      utteranceId: number;
      isInterim: boolean;
      startSeconds: number;
      endSeconds: number;
      text: string;
      language?: string;
      device: 'webgpu' | 'wasm';
    }
  | { type: 'live-error'; segmentId: number; utteranceId: number; isInterim: boolean; message: string }
  | { type: 'cache-cleared'; supported: boolean; deletedCaches: string[] }
  | { type: 'error'; message: string };
