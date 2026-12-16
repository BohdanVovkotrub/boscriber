import { AutoProcessor, env } from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/webgpu';
import { buildSplitExecutionProviders, buildSplitOnnxSessionOptions } from './modelDtype.js';
import { loadCachedHuggingFaceArtifactBlobUrl } from './splitOnnxCache';
import { createSplitHiddenStateStore, type SplitHiddenStateStore } from './splitHiddenStateStore.js';
import { encodeFloat32ToFloat16 } from './splitWhisperPlan.js';
import { completeWorkerSelfDispose } from './workerLifecycle.js';

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
env.useWasmCache = true;

ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}vendor/vad/`;
ort.env.wasm.numThreads = 1;

export type WhisperEncoderWorkerRequest =
  | {
      type: 'init';
      repository: string;
      modelId: string;
      sessionId: string;
      encoderArtifact: string;
      executionProvider: 'wasm' | 'webgpu';
      maxSingleArtifactBytes: number;
      numMelBins: number;
      hiddenSize: number;
      maxSourcePositions: number;
      isIos: boolean;
      useOpfs: boolean;
    }
  | {
      type: 'encode-segment';
      segmentId: string;
      samples: Float32Array;
    }
  | { type: 'dispose' };

export type WhisperEncoderWorkerResponse =
  | { type: 'download-progress'; percent: number; artifact: string }
  | { type: 'trace'; event: string; data?: Record<string, unknown> }
  | { type: 'ready'; inputNames: string[]; outputNames: string[]; storageBackend: 'opfs' | 'single-segment-memory' }
  | {
      type: 'encoded-segment';
      segmentId: string;
      dims: [number, number, number];
      byteLength: number;
      elapsedMs: number;
      storedInOpfs: boolean;
      fallbackBuffer?: ArrayBuffer;
    }
  | { type: 'disposed' }
  | { type: 'error'; stage: 'session-init' | 'inference' | 'storage'; message: string };

type WorkerScope = {
  onmessage: ((event: MessageEvent<WhisperEncoderWorkerRequest>) => void) | null;
  postMessage: (message: WhisperEncoderWorkerResponse, transfer?: Transferable[]) => void;
  close: () => void;
};

const workerSelf = self as unknown as WorkerScope;

let encoderSession: ort.InferenceSession | null = null;
let processor: ((audio: Float32Array) => Promise<{ input_features: { data: Float32Array; dims: number[]; dispose?: () => void } }>) | null = null;
let hiddenStore: SplitHiddenStateStore | null = null;
let expectedConfig: {
  numMelBins: number;
  hiddenSize: number;
  maxSourcePositions: number;
  useOpfs: boolean;
  inputDtype: 'float16' | 'float32';
} | null = null;
let disposing = false;
let activeOperation: Promise<void> = Promise.resolve();

function emitTrace(event: string, data?: Record<string, unknown>) {
  workerSelf.postMessage({ type: 'trace', event, data });
}

function flushTraceTick() {
  return new Promise<void>((resolve) => setTimeout(resolve, 20));
}

async function releaseAllResources() {
  const sessionToRelease = encoderSession;
  encoderSession = null;
  processor = null;
  hiddenStore = null;
  expectedConfig = null;
  if (sessionToRelease) {
    await sessionToRelease.release().catch(() => {});
  }
  const webgpuEnv = (ort.env as { webgpu?: { device?: { destroy?: () => void } } }).webgpu;
  if (webgpuEnv?.device && typeof webgpuEnv.device.destroy === 'function') {
    try {
      webgpuEnv.device.destroy();
    } catch {
      // Ignore WebGPU device destroy errors during teardown.
    }
    webgpuEnv.device = undefined;
  }
}

workerSelf.onmessage = (event: MessageEvent<WhisperEncoderWorkerRequest>) => {
  const request = event.data;

  if (request.type === 'dispose') {
    disposing = true;
    void activeOperation.finally(() =>
      completeWorkerSelfDispose({
        release: releaseAllResources,
        postMessage: (msg) => workerSelf.postMessage(msg as WhisperEncoderWorkerResponse),
        closeWorker: () => workerSelf.close(),
      }),
    );
    return;
  }

  if (disposing) return;

  activeOperation = activeOperation.then(async () => {
    if (disposing) return;

    if (request.type === 'init') {
      try {
        ort.env.wasm.numThreads = 1;
        const initStartedAt = performance.now();
        emitTrace('encoder:init-start', {
          artifact: request.encoderArtifact,
          useOpfs: request.useOpfs,
        });
        const [loadedProcessor, store, artifactHandle] = await Promise.all([
          AutoProcessor.from_pretrained(request.repository),
          request.useOpfs
            ? createSplitHiddenStateStore({
                sessionId: request.sessionId,
                modelId: request.modelId,
                allowSingleSegmentMemoryFallback: false,
              })
            : Promise.resolve(null),
          loadCachedHuggingFaceArtifactBlobUrl(request.repository, request.encoderArtifact, {
            maxBytes: request.maxSingleArtifactBytes,
            onProgress: (percent) => {
              workerSelf.postMessage({
                type: 'download-progress',
                percent,
                artifact: request.encoderArtifact,
              });
            },
          }),
        ]);

        if (disposing) {
          artifactHandle.revoke();
          return;
        }

        const artifactMB = Number((artifactHandle.byteLength / (1024 * 1024)).toFixed(1));
        emitTrace('encoder:bytes-loaded', {
          mb: artifactMB,
          ms: Math.round(performance.now() - initStartedAt),
          mode: 'blob-url',
          storageBackend: store ? store.backend : 'memory-fallback',
        });

        const ep = request.executionProvider === 'webgpu' ? 'webgpu' : 'wasm';
        const executionProviders = buildSplitExecutionProviders(ep, { isIos: request.isIos });
        const sessionOptions = buildSplitOnnxSessionOptions(ep, { isIos: request.isIos });
        emitTrace('encoder:session-creating', {
          ep,
          mb: artifactMB,
          hasGpu: Boolean(typeof navigator !== 'undefined' && 'gpu' in navigator),
          gpuBufCache: typeof executionProviders[0] === 'object' ? executionProviders[0].storageBufferCacheMode ?? 'default' : 'n/a',
          graphOpt: sessionOptions.graphOptimizationLevel ?? 'all',
          disablePrepacking: sessionOptions.extra?.session?.disable_prepacking ?? '0',
        });
        await flushTraceTick();

        const sessionStart = performance.now();
        let session: ort.InferenceSession;
        try {
          session = await ort.InferenceSession.create(artifactHandle.blobUrl, {
            executionProviders: executionProviders as ort.InferenceSession.ExecutionProviderConfig[],
            ...sessionOptions,
          });
        } finally {
          artifactHandle.revoke();
        }
        emitTrace('encoder:session-ready', {
          ep,
          ms: Math.round(performance.now() - sessionStart),
        });

        if (disposing) {
          await session.release();
          return;
        }

        const inputNames = [...session.inputNames];
        const outputNames = [...session.outputNames];
        if (!inputNames.includes('input_features') || !outputNames.includes('last_hidden_state')) {
          await session.release();
          throw new Error(
            `Несумісний граф Encoder ONNX: входи [${inputNames.join(', ')}], виходи [${outputNames.join(', ')}].`,
          );
        }

        const inputMeta = Array.isArray(session.inputMetadata)
          ? (session.inputMetadata as Array<{ name?: string; type?: string }>)
          : [];
        const inputFeaturesMeta = inputMeta.find((m) => m?.name === 'input_features');
        const inputDtype: 'float16' | 'float32' =
          inputFeaturesMeta?.type === 'float16' ? 'float16' : 'float32';

        encoderSession = session;
        processor = loadedProcessor as unknown as typeof processor;
        hiddenStore = store;
        expectedConfig = {
          numMelBins: request.numMelBins,
          hiddenSize: request.hiddenSize,
          maxSourcePositions: request.maxSourcePositions,
          useOpfs: Boolean(store && store.backend === 'opfs'),
          inputDtype,
        };
        emitTrace('encoder:graph-contract', { inputDtype });

        workerSelf.postMessage({
          type: 'ready',
          inputNames,
          outputNames,
          storageBackend: expectedConfig.useOpfs ? 'opfs' : 'single-segment-memory',
        });
      } catch (error) {
        await releaseAllResources().catch(() => {});
        const isQuota = error instanceof Error && error.name === 'QuotaExceededError';
        workerSelf.postMessage({
          type: 'error',
          stage: isQuota ? 'storage' : 'session-init',
          message: error instanceof Error ? error.message : 'Не вдалося ініціалізувати Encoder ONNX.',
        });
      }
      return;
    }

    if (request.type === 'encode-segment') {
      if (!encoderSession || !processor || !expectedConfig) {
        workerSelf.postMessage({
          type: 'error',
          stage: 'inference',
          message: 'Encoder Worker не ініціалізовано.',
        });
        return;
      }

      const startedAt = performance.now();
      let ortInput: ort.Tensor | null = null;
      let ortOutput: ort.Tensor | null = null;
      let procTensor: { data: Float32Array; dims: number[]; dispose?: () => void } | null = null;

      try {
        emitTrace('encoder:seg-start', {
          segmentId: request.segmentId,
          samples: request.samples.length,
        });
        const processed = await processor(request.samples);
        procTensor = processed.input_features;
        const melDims = Array.from(procTensor.dims);
        if (melDims.length !== 3 || melDims[1] !== expectedConfig.numMelBins) {
          throw new Error(
            `Несумісна форма mel-спектрограми [${melDims.join(', ')}] (очікувалось numMelBins=${expectedConfig.numMelBins}).`,
          );
        }

        const melData =
          procTensor.data instanceof Float32Array ? procTensor.data : new Float32Array(procTensor.data);
        emitTrace('encoder:mel-ready', {
          segmentId: request.segmentId,
          dims: melDims,
          ms: Math.round(performance.now() - startedAt),
        });
        await flushTraceTick();

        const runStart = performance.now();
        if (expectedConfig.inputDtype === 'float16') {
          const melFp16 = encodeFloat32ToFloat16(melData);
          ortInput = new ort.Tensor('float16', melFp16, melDims);
        } else {
          ortInput = new ort.Tensor('float32', melData, melDims);
        }
        const outputs = await encoderSession.run({ input_features: ortInput });
        ortOutput = outputs.last_hidden_state;

        if (!ortOutput || !ortOutput.data) {
          throw new Error('Encoder не повернув тензор last_hidden_state.');
        }

        const outDims = Array.from(ortOutput.dims) as [number, number, number];
        emitTrace('encoder:ort-run-done', {
          segmentId: request.segmentId,
          dims: outDims,
          outType: ortOutput.type,
          ms: Math.round(performance.now() - runStart),
        });
        if (
          outDims.length !== 3 ||
          outDims[2] !== expectedConfig.hiddenSize ||
          outDims[1] > expectedConfig.maxSourcePositions
        ) {
          throw new Error(
            `Несумісна форма encoder_hidden_states [${outDims.join(', ')}] (очікувалось hiddenSize=${expectedConfig.hiddenSize}).`,
          );
        }

        let fp16: Uint16Array;
        if (ortOutput.type === 'float16') {
          const rawView = ortOutput.data as ArrayBufferView;
          fp16 = new Uint16Array(rawView.buffer.slice(rawView.byteOffset, rawView.byteOffset + rawView.byteLength));
        } else if (ortOutput.data instanceof Float32Array) {
          fp16 = encodeFloat32ToFloat16(ortOutput.data);
        } else {
          throw new Error(`Непідтримуваний тип виходу Encoder (${ortOutput.type}).`);
        }
        const elapsedMs = Math.round(performance.now() - startedAt);

        if (expectedConfig.useOpfs && hiddenStore) {
          await hiddenStore.writeSegment(request.segmentId, fp16, { dims: outDims, dtype: 'float16' });
          emitTrace('encoder:opfs-written', {
            segmentId: request.segmentId,
            mb: Number((fp16.byteLength / (1024 * 1024)).toFixed(2)),
            ms: elapsedMs,
          });
          workerSelf.postMessage({
            type: 'encoded-segment',
            segmentId: request.segmentId,
            dims: outDims,
            byteLength: fp16.byteLength,
            elapsedMs,
            storedInOpfs: true,
          });
        } else {
          const transferable = new ArrayBuffer(fp16.byteLength);
          new Uint16Array(transferable).set(fp16);
          workerSelf.postMessage(
            {
              type: 'encoded-segment',
              segmentId: request.segmentId,
              dims: outDims,
              byteLength: fp16.byteLength,
              elapsedMs,
              storedInOpfs: false,
              fallbackBuffer: transferable,
            },
            [transferable],
          );
        }
      } catch (error) {
        const isQuota = error instanceof Error && error.name === 'QuotaExceededError';
        workerSelf.postMessage({
          type: 'error',
          stage: isQuota ? 'storage' : 'inference',
          message: error instanceof Error ? error.message : 'Помилка кодування аудіосегмента.',
        });
      } finally {
        if (ortOutput && typeof ortOutput.dispose === 'function') {
          try {
            ortOutput.dispose();
          } catch {
            // Ignore dispose errors.
          }
        }
        if (ortInput && typeof ortInput.dispose === 'function') {
          try {
            ortInput.dispose();
          } catch {
            // Ignore dispose errors.
          }
        }
        if (procTensor && typeof procTensor.dispose === 'function') {
          try {
            procTensor.dispose();
          } catch {
            // Ignore dispose errors.
          }
        }
      }
    }
  });
};
