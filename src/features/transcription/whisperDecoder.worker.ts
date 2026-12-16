import {
  AutoConfig,
  AutoTokenizer,
  env,
  Tensor,
  WhisperForConditionalGeneration,
} from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/webgpu';
import { buildSplitExecutionProviders, buildSplitOnnxSessionOptions } from './modelDtype.js';
import { WHISPER_NO_REPEAT_NGRAM_SIZE } from './repetitionGuard.js';
import {
  configureDecoderOnlyWhisperModel,
  createOrtSessionBridge,
  decodeHiddenStateWithModel,
} from './splitDecoderSession.js';
import { createSplitHiddenStateStore, type SplitHiddenStateStore } from './splitHiddenStateStore.js';
import { loadCachedHuggingFaceArtifactBlobUrl, loadCachedJsonConfig } from './splitOnnxCache';
import { decodeFloat16ToFloat32 } from './splitWhisperPlan.js';
import { completeWorkerSelfDispose } from './workerLifecycle.js';

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
env.useWasmCache = true;

ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}vendor/vad/`;
ort.env.wasm.numThreads = 1;

export type WhisperDecoderWorkerRequest =
  | {
      type: 'init';
      repository: string;
      modelId: string;
      sessionId: string;
      decoderArtifact: string;
      executionProvider: 'wasm' | 'webgpu';
      maxSingleArtifactBytes: number;
      hiddenSize: number;
      isIos: boolean;
      useOpfs: boolean;
    }
  | {
      type: 'decode-segment';
      segmentId: string;
      language: string | null;
      numBeams?: number;
      fallbackBuffer?: ArrayBuffer;
      fallbackDims?: [number, number, number];
    }
  | { type: 'dispose' };

export type WhisperDecoderWorkerResponse =
  | { type: 'download-progress'; percent: number; artifact: string }
  | { type: 'trace'; event: string; data?: Record<string, unknown> }
  | { type: 'ready'; inputNames: string[]; outputNames: string[] }
  | { type: 'segment-progress'; segmentId: string; tokenCount: number }
  | {
      type: 'decoded-segment';
      segmentId: string;
      text: string;
      language?: string;
      elapsedMs: number;
    }
  | { type: 'disposed' }
  | { type: 'error'; stage: 'session-init' | 'inference' | 'storage'; message: string };

type WorkerScope = {
  onmessage: ((event: MessageEvent<WhisperDecoderWorkerRequest>) => void) | null;
  postMessage: (message: WhisperDecoderWorkerResponse) => void;
  close: () => void;
};

const workerSelf = self as unknown as WorkerScope;

type DecoderModelHandle = {
  config?: { max_target_positions?: number };
  generation_config?: { lang_to_id?: Record<string, number> };
  generate: (opts: Record<string, unknown>) => Promise<unknown>;
  dispose?: () => Promise<unknown>;
};

let decoderModel: DecoderModelHandle | null = null;
let rawDecoderSession: ort.InferenceSession | null = null;
let tokenizer: { decode: (tokenIds: number[], opts?: Record<string, unknown>) => string } | null = null;
let hiddenStore: SplitHiddenStateStore | null = null;
let expectedHiddenSize = 0;
let disposing = false;
let activeOperation: Promise<void> = Promise.resolve();

function emitTrace(event: string, data?: Record<string, unknown>) {
  workerSelf.postMessage({ type: 'trace', event, data });
}

function flushTraceTick() {
  return new Promise<void>((resolve) => setTimeout(resolve, 20));
}

async function releaseAllResources() {
  const modelToDispose = decoderModel;
  const sessionToRelease = rawDecoderSession;
  decoderModel = null;
  rawDecoderSession = null;
  tokenizer = null;
  hiddenStore = null;
  expectedHiddenSize = 0;

  if (modelToDispose && typeof modelToDispose.dispose === 'function') {
    await modelToDispose.dispose().catch(() => {});
  } else if (sessionToRelease) {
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

workerSelf.onmessage = (event: MessageEvent<WhisperDecoderWorkerRequest>) => {
  const request = event.data;

  if (request.type === 'dispose') {
    disposing = true;
    void activeOperation.finally(() =>
      completeWorkerSelfDispose({
        release: releaseAllResources,
        postMessage: (msg) => workerSelf.postMessage(msg as WhisperDecoderWorkerResponse),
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
        emitTrace('decoder:init-start', {
          artifact: request.decoderArtifact,
          useOpfs: request.useOpfs,
        });
        const [config, loadedTokenizer, generationConfig, store, artifactHandle] = await Promise.all([
          AutoConfig.from_pretrained(request.repository),
          AutoTokenizer.from_pretrained(request.repository),
          loadCachedJsonConfig<Record<string, unknown>>(request.repository, 'generation_config.json').catch(() => ({})),
          request.useOpfs
            ? createSplitHiddenStateStore({
                sessionId: request.sessionId,
                modelId: request.modelId,
                allowSingleSegmentMemoryFallback: false,
              })
            : Promise.resolve(null),
          loadCachedHuggingFaceArtifactBlobUrl(request.repository, request.decoderArtifact, {
            maxBytes: request.maxSingleArtifactBytes,
            onProgress: (percent) => {
              workerSelf.postMessage({
                type: 'download-progress',
                percent,
                artifact: request.decoderArtifact,
              });
            },
          }),
        ]);

        if (disposing) {
          artifactHandle.revoke();
          return;
        }

        const artifactMB = Number((artifactHandle.byteLength / (1024 * 1024)).toFixed(1));
        emitTrace('decoder:bytes-loaded', {
          mb: artifactMB,
          ms: Math.round(performance.now() - initStartedAt),
          mode: 'blob-url',
        });

        const ep = request.executionProvider === 'webgpu' ? 'webgpu' : 'wasm';
        const executionProviders = buildSplitExecutionProviders(ep, { isIos: request.isIos });
        const sessionOptions = buildSplitOnnxSessionOptions(ep, { isIos: request.isIos });
        emitTrace('decoder:session-creating', {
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
        emitTrace('decoder:session-ready', {
          ep,
          ms: Math.round(performance.now() - sessionStart),
        });

        if (disposing) {
          await session.release();
          return;
        }

        const inputNames = [...session.inputNames];
        const outputNames = [...session.outputNames];
        if (!inputNames.includes('input_ids') || !inputNames.includes('encoder_hidden_states')) {
          await session.release();
          throw new Error(
            `Несумісний граф Decoder ONNX: входи [${inputNames.join(', ')}], виходи [${outputNames.join(', ')}].`,
          );
        }

        const inputMeta = Array.isArray(session.inputMetadata)
          ? (session.inputMetadata as Array<{ name?: string; type?: string }>)
          : [];
        const pkvMeta = inputMeta.find((m) => typeof m?.name === 'string' && m.name.startsWith('past_key_values.'));
        const kvCacheDtype = pkvMeta?.type === 'float16' ? 'float16' : 'float32';

        const bridgedSession = createOrtSessionBridge(session, {
          OrtTensor: ort.Tensor as unknown as new (type: string, data: unknown, dims: readonly number[]) => unknown,
          TransformersTensor: Tensor as unknown as new (type: string, data: unknown, dims: readonly number[]) => {
            ort_tensor?: unknown;
            dispose?: () => void;
          },
          sessionConfig: { kv_cache_dtype: kvCacheDtype },
        });
        emitTrace('decoder:graph-contract', { kvCacheDtype });

        const modelCtor = WhisperForConditionalGeneration as unknown as new (
          cfg: unknown,
          sessions: Record<string, unknown>,
          configs: Record<string, unknown>,
        ) => DecoderModelHandle;

        const modelInstance = new modelCtor(
          config,
          { decoder_model_merged: bridgedSession },
          { generation_config: generationConfig },
        );
        configureDecoderOnlyWhisperModel(modelInstance);

        rawDecoderSession = session;
        decoderModel = modelInstance;
        tokenizer = loadedTokenizer as unknown as typeof tokenizer;
        hiddenStore = store;
        expectedHiddenSize = request.hiddenSize;

        workerSelf.postMessage({
          type: 'ready',
          inputNames,
          outputNames,
        });
      } catch (error) {
        await releaseAllResources().catch(() => {});
        workerSelf.postMessage({
          type: 'error',
          stage: 'session-init',
          message: error instanceof Error ? error.message : 'Не вдалося ініціалізувати Decoder ONNX.',
        });
      }
      return;
    }

    if (request.type === 'decode-segment') {
      if (!decoderModel || !tokenizer) {
        workerSelf.postMessage({
          type: 'error',
          stage: 'inference',
          message: 'Decoder Worker не ініціалізовано.',
        });
        return;
      }

      const startedAt = performance.now();
      try {
        emitTrace('decoder:seg-start', {
          segmentId: request.segmentId,
          language: request.language ?? 'auto',
          beams: request.numBeams ?? 1,
        });
        let fp16Data: Uint16Array;
        let dims: [number, number, number];

        if (request.fallbackBuffer && request.fallbackDims) {
          fp16Data = new Uint16Array(request.fallbackBuffer);
          dims = request.fallbackDims;
        } else if (hiddenStore) {
          const loaded = await hiddenStore.readSegment(request.segmentId);
          fp16Data = loaded.data;
          dims = loaded.meta.dims;
        } else {
          throw new Error('Проміжні дані encoder_hidden_states недоступні для декодування.');
        }

        emitTrace('decoder:opfs-read', {
          segmentId: request.segmentId,
          dims,
          mb: Number((fp16Data.byteLength / (1024 * 1024)).toFixed(2)),
        });
        await flushTraceTick();

        if (dims[2] !== expectedHiddenSize) {
          throw new Error(`Невідповідність розмірності hidden state (${dims[2]} ≠ ${expectedHiddenSize}).`);
        }

        const hiddenStatesFloat32 = decodeFloat16ToFloat32(fp16Data);
        let generatedTokenCount = 0;
        let isInitialPrompt = true;

        const streamer = {
          put(batch: unknown) {
            if (isInitialPrompt) {
              isInitialPrompt = false;
              return;
            }
            if (Array.isArray(batch)) {
              generatedTokenCount += batch.reduce(
                (sum, row) => sum + (Array.isArray(row) ? row.length : 1),
                0,
              );
              workerSelf.postMessage({
                type: 'segment-progress',
                segmentId: request.segmentId,
                tokenCount: generatedTokenCount,
              });
            }
          },
          end() {},
        };

        const decoded = await decodeHiddenStateWithModel({
          model: decoderModel,
          tokenizer,
          TransformersTensor: Tensor as unknown as new (
            type: string,
            data: Float32Array,
            dims: readonly number[],
          ) => { dispose?: () => void },
          hiddenStatesFloat32,
          dims,
          language: request.language,
          numBeams: request.numBeams,
          noRepeatNgramSize: WHISPER_NO_REPEAT_NGRAM_SIZE,
          streamer,
        });

        const elapsedMs = Math.round(performance.now() - startedAt);
        emitTrace('decoder:seg-done', {
          segmentId: request.segmentId,
          chars: decoded.text.length,
          lang: decoded.language ?? request.language ?? 'auto',
          ms: elapsedMs,
        });

        workerSelf.postMessage({
          type: 'decoded-segment',
          segmentId: request.segmentId,
          text: decoded.text,
          language: decoded.language,
          elapsedMs,
        });
      } catch (error) {
        workerSelf.postMessage({
          type: 'error',
          stage: 'inference',
          message: error instanceof Error ? error.message : 'Помилка декодування сегмента.',
        });
      }
    }
  });
};
