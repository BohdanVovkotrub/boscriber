import type { ModelOption, SplitMobileProfile } from '../models/modelCatalog';
import {
  cleanupAllSplitTempSessions,
  createSplitHiddenStateStore,
  probeSplitHiddenStateStorage,
} from './splitHiddenStateStore.js';
import { resolveAdaptiveDecoderBatchLimits } from './splitWhisperPlan.js';
import {
  runSplitWhisperOrchestrator,
  type SplitDecodedSegment,
  type SplitDecoderSessionHandle,
  type SplitEncoderSessionHandle,
  type SplitInputSegment,
  type SplitTelemetry,
} from './splitWhisperOrchestrator.js';
import { disposeWorkerGracefully } from './workerLifecycle.js';
import type {
  WhisperEncoderWorkerRequest,
  WhisperEncoderWorkerResponse,
} from './whisperEncoder.worker';
import type {
  WhisperDecoderWorkerRequest,
  WhisperDecoderWorkerResponse,
} from './whisperDecoder.worker';

class SplitStageError extends Error {
  splitStage: 'session-init' | 'inference' | 'storage';
  constructor(message: string, stage: 'session-init' | 'inference' | 'storage') {
    super(message);
    this.name = stage === 'storage' && /місця|quota/i.test(message) ? 'QuotaExceededError' : 'Error';
    this.splitStage = stage;
  }
}

function createBrowserEncoderSession(options: {
  repository: string;
  modelId: string;
  sessionId: string;
  profile: SplitMobileProfile;
  executionProvider?: 'wasm' | 'webgpu';
  isIos: boolean;
  useOpfs: boolean;
  signal?: AbortSignal;
  onDownloadProgress?: (percent: number) => void;
  onTrace?: (event: string, data?: Record<string, unknown>) => void;
}): Promise<SplitEncoderSessionHandle> {
  const {
    repository,
    modelId,
    sessionId,
    profile,
    executionProvider,
    isIos,
    useOpfs,
    signal,
    onDownloadProgress,
    onTrace,
  } = options;

  return new Promise<SplitEncoderSessionHandle>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Операцію скасовано.', 'AbortError'));
      return;
    }

    const worker = new Worker(new URL('./whisperEncoder.worker.ts', import.meta.url), {
      type: 'module',
    });

    let settledInit = false;
    let disposed = false;
    let pendingEncode: {
      resolve: (res: {
        segmentId: string;
        dims: [number, number, number];
        byteLength: number;
        elapsedMs: number;
        storedInOpfs: boolean;
        fallbackBuffer?: ArrayBuffer;
      }) => void;
      reject: (err: Error) => void;
    } | null = null;

    const dispose = async () => {
      if (disposed) return;
      disposed = true;
      signal?.removeEventListener('abort', onAbort);
      if (pendingEncode) {
        const pending = pendingEncode;
        pendingEncode = null;
        pending.reject(new DOMException('Операцію скасовано.', 'AbortError'));
      }
      const outcome = await disposeWorkerGracefully(worker);
      onTrace?.('encoder:worker-closed', { ...outcome });
    };

    const onAbort = () => {
      void dispose();
      if (!settledInit) {
        settledInit = true;
        reject(new DOMException('Операцію скасовано.', 'AbortError'));
      }
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    worker.onmessage = (event: MessageEvent<WhisperEncoderWorkerResponse>) => {
      const msg = event.data;
      if (msg.type === 'trace') {
        onTrace?.(msg.event, msg.data);
      } else if (msg.type === 'download-progress') {
        onDownloadProgress?.(msg.percent);
      } else if (msg.type === 'ready') {
        if (!settledInit) {
          settledInit = true;
          resolve({
            encodeSegment: ({ segmentId, samples }) =>
              new Promise((resEncode, rejEncode) => {
                if (disposed || signal?.aborted) {
                  rejEncode(new DOMException('Операцію скасовано.', 'AbortError'));
                  return;
                }
                pendingEncode = { resolve: resEncode, reject: rejEncode };
                const transferable = samples.slice();
                const req: WhisperEncoderWorkerRequest = {
                  type: 'encode-segment',
                  segmentId,
                  samples: transferable,
                };
                worker.postMessage(req, [transferable.buffer]);
              }),
            dispose,
          });
        }
      } else if (msg.type === 'encoded-segment') {
        if (pendingEncode) {
          const pending = pendingEncode;
          pendingEncode = null;
          pending.resolve({
            segmentId: msg.segmentId,
            dims: msg.dims,
            byteLength: msg.byteLength,
            elapsedMs: msg.elapsedMs,
            storedInOpfs: msg.storedInOpfs,
            fallbackBuffer: msg.fallbackBuffer,
          });
        }
      } else if (msg.type === 'error') {
        const err = new SplitStageError(msg.message, msg.stage);
        if (!settledInit) {
          settledInit = true;
          void dispose().finally(() => reject(err));
        } else if (pendingEncode) {
          const pending = pendingEncode;
          pendingEncode = null;
          pending.reject(err);
        }
      }
    };

    worker.onerror = (event) => {
      const err = new SplitStageError(
        event.message || 'Аварійна помилка в Encoder Worker.',
        settledInit ? 'inference' : 'session-init',
      );
      if (!settledInit) {
        settledInit = true;
        void dispose().finally(() => reject(err));
      } else if (pendingEncode) {
        const pending = pendingEncode;
        pendingEncode = null;
        pending.reject(err);
      }
    };

    const initRequest: WhisperEncoderWorkerRequest = {
      type: 'init',
      repository,
      modelId,
      sessionId,
      encoderArtifact: profile.encoderArtifact,
      executionProvider: executionProvider ?? profile.encoderExecutionProvider ?? profile.executionProvider,
      maxSingleArtifactBytes: profile.maxSingleArtifactBytes,
      numMelBins: profile.numMelBins,
      hiddenSize: profile.hiddenSize,
      maxSourcePositions: profile.maxSourcePositions,
      isIos,
      useOpfs,
    };
    worker.postMessage(initRequest);
  });
}

function createBrowserDecoderSession(options: {
  repository: string;
  modelId: string;
  sessionId: string;
  profile: SplitMobileProfile;
  isIos: boolean;
  useOpfs: boolean;
  signal?: AbortSignal;
  onDownloadProgress?: (percent: number) => void;
  onTrace?: (event: string, data?: Record<string, unknown>) => void;
}): Promise<SplitDecoderSessionHandle> {
  const { repository, modelId, sessionId, profile, isIos, useOpfs, signal, onDownloadProgress, onTrace } = options;

  return new Promise<SplitDecoderSessionHandle>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException('Операцію скасовано.', 'AbortError'));
      return;
    }

    const worker = new Worker(new URL('./whisperDecoder.worker.ts', import.meta.url), {
      type: 'module',
    });

    let settledInit = false;
    let disposed = false;
    let activeTokenProgress: ((tokenCount: number) => void) | undefined;
    let pendingDecode: {
      resolve: (res: { segmentId: string; text: string; language?: string; elapsedMs: number }) => void;
      reject: (err: Error) => void;
    } | null = null;

    const dispose = async () => {
      if (disposed) return;
      disposed = true;
      signal?.removeEventListener('abort', onAbort);
      activeTokenProgress = undefined;
      if (pendingDecode) {
        const pending = pendingDecode;
        pendingDecode = null;
        pending.reject(new DOMException('Операцію скасовано.', 'AbortError'));
      }
      const outcome = await disposeWorkerGracefully(worker);
      onTrace?.('decoder:worker-closed', { ...outcome });
    };

    const onAbort = () => {
      void dispose();
      if (!settledInit) {
        settledInit = true;
        reject(new DOMException('Операцію скасовано.', 'AbortError'));
      }
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    worker.onmessage = (event: MessageEvent<WhisperDecoderWorkerResponse>) => {
      const msg = event.data;
      if (msg.type === 'trace') {
        onTrace?.(msg.event, msg.data);
      } else if (msg.type === 'download-progress') {
        onDownloadProgress?.(msg.percent);
      } else if (msg.type === 'ready') {
        if (!settledInit) {
          settledInit = true;
          resolve({
            decodeSegment: ({ segmentId, language, numBeams, fallbackBuffer, fallbackDims, onTokenProgress }) =>
              new Promise((resDecode, rejDecode) => {
                if (disposed || signal?.aborted) {
                  rejDecode(new DOMException('Операцію скасовано.', 'AbortError'));
                  return;
                }
                activeTokenProgress = onTokenProgress;
                pendingDecode = { resolve: resDecode, reject: rejDecode };
                const req: WhisperDecoderWorkerRequest = {
                  type: 'decode-segment',
                  segmentId,
                  language,
                  numBeams,
                  ...(fallbackBuffer && fallbackDims ? { fallbackBuffer, fallbackDims } : {}),
                };
                if (fallbackBuffer) {
                  worker.postMessage(req, [fallbackBuffer]);
                } else {
                  worker.postMessage(req);
                }
              }),
            dispose,
          });
        }
      } else if (msg.type === 'segment-progress') {
        activeTokenProgress?.(msg.tokenCount);
      } else if (msg.type === 'decoded-segment') {
        activeTokenProgress = undefined;
        if (pendingDecode) {
          const pending = pendingDecode;
          pendingDecode = null;
          pending.resolve({
            segmentId: msg.segmentId,
            text: msg.text,
            language: msg.language,
            elapsedMs: msg.elapsedMs,
          });
        }
      } else if (msg.type === 'error') {
        activeTokenProgress = undefined;
        const err = new SplitStageError(msg.message, msg.stage);
        if (!settledInit) {
          settledInit = true;
          void dispose().finally(() => reject(err));
        } else if (pendingDecode) {
          const pending = pendingDecode;
          pendingDecode = null;
          pending.reject(err);
        }
      }
    };

    worker.onerror = (event) => {
      activeTokenProgress = undefined;
      const err = new SplitStageError(
        event.message || 'Аварійна помилка в Decoder Worker.',
        settledInit ? 'inference' : 'session-init',
      );
      if (!settledInit) {
        settledInit = true;
        void dispose().finally(() => reject(err));
      } else if (pendingDecode) {
        const pending = pendingDecode;
        pendingDecode = null;
        pending.reject(err);
      }
    };

    const initRequest: WhisperDecoderWorkerRequest = {
      type: 'init',
      repository,
      modelId,
      sessionId,
      decoderArtifact: profile.decoderArtifact,
      executionProvider: profile.decoderExecutionProvider ?? profile.executionProvider,
      maxSingleArtifactBytes: profile.maxSingleArtifactBytes,
      hiddenSize: profile.hiddenSize,
      isIos,
      useOpfs,
    };
    worker.postMessage(initRequest);
  });
}

export async function runSplitWhisperSegments(options: {
  model: ModelOption;
  profile: SplitMobileProfile;
  segments: SplitInputSegment[];
  totalAudioSeconds: number;
  fileDurationSeconds?: number;
  initialCompletedAudioSeconds?: number;
  initialProgress?: number | null;
  language: string | null;
  numBeams?: number;
  isIos: boolean;
  signal?: AbortSignal;
  onProgress?: (percent: number, source?: 'model-download' | 'transcription') => void;
  onStatus?: (status: string) => void;
  onSegmentDecoded?: (segment: SplitDecodedSegment) => Promise<void> | void;
  onTrace?: (event: string, data?: Record<string, unknown>) => void;
}): Promise<{
  decodedSegments: SplitDecodedSegment[];
  lastProgress: number | null;
  telemetry: SplitTelemetry;
}> {
  const {
    model,
    profile,
    segments,
    totalAudioSeconds,
    fileDurationSeconds,
    initialCompletedAudioSeconds = 0,
    initialProgress = null,
    language,
    numBeams = 1,
    isIos,
    signal,
    onProgress,
    onStatus,
    onSegmentDecoded,
    onTrace,
  } = options;

  const sessionId = `split-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const cleanedStale = await cleanupAllSplitTempSessions({ keepSessionId: sessionId }).catch(() => ({
    supported: false,
    removedSessions: 0,
  }));

  const storageProbe = await probeSplitHiddenStateStorage();
  onTrace?.('split:storage-probe', {
    opfsAvailable: storageProbe.opfsAvailable,
    freeMB:
      storageProbe.freeBytes !== null ? Number((storageProbe.freeBytes / (1024 * 1024)).toFixed(1)) : null,
    hasEnoughSpace: storageProbe.hasEnoughSpace,
    maxBatch: storageProbe.maxRecommendedBatchSegments,
    staleRemoved: cleanedStale.removedSessions,
  });
  if (storageProbe.opfsAvailable && !storageProbe.hasEnoughSpace) {
    const quotaErr = new Error('Недостатньо вільного місця в сховищі пристрою для проміжних даних моделі.');
    quotaErr.name = 'QuotaExceededError';
    throw quotaErr;
  }

  const store = await createSplitHiddenStateStore({
    sessionId,
    modelId: model.id,
    allowSingleSegmentMemoryFallback: true,
  });
  const useOpfs = store.backend === 'opfs';
  const initialEncoderEp = profile.encoderExecutionProvider ?? profile.executionProvider;
  const adaptiveDecoderLimits = resolveAdaptiveDecoderBatchLimits(fileDurationSeconds ?? totalAudioSeconds);
  const encoderMaxSegmentsPerWorker =
    profile.maxBatchSegments ?? (isIos ? 1 : storageProbe.maxRecommendedBatchSegments);
  const decoderMaxBatchSegments = useOpfs
    ? Math.max(1, Math.min(adaptiveDecoderLimits.maxDecoderBatchSegments, store.maxSafeBatchSegments))
    : 1;
  onTrace?.('split:store-ready', {
    backend: store.backend,
    maxSafeBatch: store.maxSafeBatchSegments,
    decoderMaxBatch: decoderMaxBatchSegments,
    encoderPerWorker: encoderMaxSegmentsPerWorker,
    segments: segments.length,
  });

  const result = await runSplitWhisperOrchestrator({
    segments,
    totalAudioSeconds,
    initialCompletedAudioSeconds,
    initialProgress,
    language,
    numBeams,
    allowEncoderWasmFallback: initialEncoderEp === 'webgpu',
    sessionInitOomBackoffMs: isIos ? [600, 1200] : [],
    maxBatchSegments: decoderMaxBatchSegments,
    encoderMaxSegmentsPerWorker,
    maxBatchAudioSeconds: adaptiveDecoderLimits.maxDecoderBatchAudioSeconds,
    store,
    signal,
    onProgress,
    onStatus,
    onSegmentDecoded,
    onTrace,
    createEncoderSession: ({ signal: s, onDownloadProgress, executionProviderOverride }) =>
      createBrowserEncoderSession({
        repository: model.repository,
        modelId: model.id,
        sessionId: store.sessionId,
        profile,
        executionProvider: executionProviderOverride ?? initialEncoderEp,
        isIos,
        useOpfs,
        signal: s,
        onDownloadProgress,
        onTrace,
      }),
    createDecoderSession: ({ signal: s, onDownloadProgress }) =>
      createBrowserDecoderSession({
        repository: model.repository,
        modelId: model.id,
        sessionId: store.sessionId,
        profile,
        isIos,
        useOpfs,
        signal: s,
        onDownloadProgress,
        onTrace,
      }),
  });

  console.info('[Whisper Web Split]', {
    modelId: model.id,
    storageBackend: store.backend,
    ...result.telemetry,
  });

  return result;
}
