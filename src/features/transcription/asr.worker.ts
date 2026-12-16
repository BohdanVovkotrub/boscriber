import { env, pipeline } from '@huggingface/transformers';
import { enableWhisperAutoLanguage } from './whisperAutoLanguage.js';
import { createWhisperProgressReporter, estimateWhisperChunkCount } from './whisperProgress.js';
import { resolveInferencePlan, type InferenceDevice } from './inferenceDevice.js';
import { mergeSpeechRegions, splitLongSpeechRegions } from './speechSegments.js';
import {
  extractWhisperLanguageCandidates,
  getWhisperLanguageCode,
  type WhisperLanguageCandidate,
} from './whisperLanguage.js';
import { runSegmentsWithFallback } from './segmentRunner.js';
import { buildOnnxSessionOptions, selectModelDtype } from './modelDtype.js';
import { WebGpuInferenceError } from './inferenceError.js';
import { summarizeAudioSegments } from './audioDiagnostics.js';
import { createAsrDebugLogger } from './asrDebug.js';
import {
  disposePipelineSafely,
  isEmptyDecoderOutputError,
  resolveLiveSegmentLanguage,
} from './liveInference.js';
import {
  cleanupIncompleteCachedModels,
  clearBrowserModelCaches,
} from '../models/modelCache.js';
import type { WhisperDtype, WhisperDtypeConfig } from '../models/modelCatalog';
import { splitTrailingBoundarySegments } from './windowedAudio.js';
import {
  collapseRepetitionHallucinations,
  WHISPER_NO_REPEAT_NGRAM_SIZE,
} from './repetitionGuard.js';
import type { WorkerRequest, WorkerResponse } from './transcriptionTypes';

type WorkerContext = {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (message: WorkerResponse) => void;
};

const workerContext = self as unknown as WorkerContext;
type Transcriber = (
  audio: Float32Array,
  options: {
    language?: string;
    task: string;
    chunk_length_s: number;
    stride_length_s: number;
    max_new_tokens?: number;
    num_beams?: number;
    no_repeat_ngram_size?: number;
  },
) => Promise<{ text: string }>;

type WhisperModel = {
  config: { max_target_positions?: number };
  generation_config?: { lang_to_id?: Record<string, number> };
  generate: (options: Record<string, unknown>) => Promise<unknown>;
  dispose?: () => Promise<unknown>;
};

type PipelineWithWhisperModel = Transcriber & {
  model: WhisperModel;
  tokenizer: { decode: (tokenIds: number[], options?: Record<string, unknown>) => string };
  dispose?: () => Promise<unknown>;
};

env.allowLocalModels = false;
env.allowRemoteModels = true;
env.useBrowserCache = true;
env.useWasmCache = true;

let loadedModelId: string | null = null;
let transcriberPromise: Promise<PipelineWithWhisperModel> | null = null;
let loadedDevice: InferenceDevice | null = null;
let pipelineGeneration = 0;
let loadedPipelineGeneration: number | null = null;
let requestSequence = 0;
let cachedLiveUtteranceLanguage: { utteranceId: number; language: string } | null = null;

async function releaseLoadedPipeline(
  reason: string,
  debug: (event: string, details?: Record<string, unknown>) => void,
  details: Record<string, unknown> = {},
) {
  const previousPromise = transcriberPromise;
  const previousGeneration = loadedPipelineGeneration;
  transcriberPromise = null;
  loadedModelId = null;
  loadedDevice = null;
  loadedPipelineGeneration = null;
  cachedLiveUtteranceLanguage = null;

  if (previousPromise) {
    const disposed = await disposePipelineSafely(previousPromise);
    debug('pipeline-cache-invalidated', {
      reason,
      previousPipelineGeneration: previousGeneration,
      disposed,
      ...details,
    });
  }
}

async function getTranscriber(
  modelId: string,
  repository: string,
  device: InferenceDevice,
  wasmDtype: WhisperDtypeConfig,
  webgpuDtype: Record<string, WhisperDtype>,
  debug: (event: string, details?: Record<string, unknown>) => void,
  runtimeOptions: {
    hasShaderF16?: boolean;
    webgpuFp16Dtype?: Record<string, WhisperDtype>;
    isIos?: boolean;
  } = {},
) {
  if (loadedModelId && loadedModelId !== modelId) {
    await releaseLoadedPipeline('model-changed', debug, {
      fromModelId: loadedModelId,
      toModelId: modelId,
    });
  }
  if (loadedDevice && loadedDevice !== device) {
    await releaseLoadedPipeline('device-changed', debug, {
      fromDevice: loadedDevice,
      toDevice: device,
    });
  }

  if (!transcriberPromise) {
    loadedModelId = modelId;
    const generation = ++pipelineGeneration;
    loadedPipelineGeneration = generation;
    const loadStartedAt = performance.now();
    const isIos = Boolean(runtimeOptions.isIos);
    const hasShaderF16 = Boolean(runtimeOptions.hasShaderF16);
    const selectedDtype = selectModelDtype(device, wasmDtype, webgpuDtype, {
      hasShaderF16,
      webgpuFp16Dtype: runtimeOptions.webgpuFp16Dtype,
    });
    const sessionOptions = buildOnnxSessionOptions(device, { isIos });
    if (device === 'wasm' || isIos) {
      const onnxBackend = env.backends.onnx as { wasm?: { numThreads?: number } } | undefined;
      if (onnxBackend?.wasm) {
        onnxBackend.wasm.numThreads = 1;
      }
    }
    debug('pipeline-load-start', {
      modelId,
      device,
      pipelineGeneration: generation,
      hasShaderF16,
      isIos,
      lowMemorySession: Boolean(sessionOptions),
    });
    transcriberPromise = pipeline('automatic-speech-recognition', repository, {
      device,
      dtype: selectedDtype,
      ...(sessionOptions ? { session_options: sessionOptions } : {}),
      progress_callback: (event) => {
        if (event.status === 'progress_total') {
          workerContext.postMessage({
            type: 'progress',
            progress: event.progress,
            status: 'Завантаження файлів моделі',
          });
        }
      },
    }).then((pipelineInstance) => {
      const asrPipeline = pipelineInstance as unknown as PipelineWithWhisperModel;
      enableWhisperAutoLanguage(asrPipeline.model);
      debug('pipeline-load-complete', {
        modelId, device, pipelineGeneration: generation,
        elapsedMs: Math.round(performance.now() - loadStartedAt),
      });
      return asrPipeline;
    });
    loadedDevice = device;
    transcriberPromise = transcriberPromise.catch(async (error: unknown) => {
      transcriberPromise = null;
      loadedModelId = null;
      loadedDevice = null;
      loadedPipelineGeneration = null;
      const cleanup = await cleanupIncompleteCachedModels([{ id: modelId, repository }]);
      debug('pipeline-load-failed', {
        modelId,
        device,
        errorName: error instanceof Error ? error.name : 'UnknownError',
        cleanedIncompleteEntries: cleanup.deletedEntries,
      });
      throw error;
    });
  } else {
    debug('pipeline-cache-reuse', {
      modelId, device, pipelineGeneration: loadedPipelineGeneration,
    });
  }

  return transcriberPromise;
}

workerContext.onmessage = async ({ data }) => {
  const requestId = ++requestSequence;
  const debug = createAsrDebugLogger(data.debugLogging, (record) => {
    workerContext.postMessage({ type: 'debug-log', record });
  });
  const requestStartedAt = performance.now();
  debug('request-start', {
    requestId,
    requestType: data.type,
    modelId: 'modelId' in data ? data.modelId : undefined,
    requestedLanguage: data.type === 'transcribe' || data.type === 'transcribe-live-segment' ? data.language ?? 'auto' : undefined,
  });
  try {
    if (data.type === 'clear-cache') {
      await releaseLoadedPipeline('clear-cache', debug);
      const result = await clearBrowserModelCaches();
      debug('cache-cleared', {
        requestId,
        supported: result.supported,
        deletedCacheCount: result.deletedCaches.length,
        elapsedMs: Math.round(performance.now() - requestStartedAt),
      });
      workerContext.postMessage({
        type: 'cache-cleared',
        supported: result.supported,
        deletedCaches: result.deletedCaches,
      });
      return;
    }

    const inferencePlan = await resolveInferencePlan(globalThis.navigator?.gpu, {
      preference: data.devicePreference ?? 'auto',
    });
    const devices = inferencePlan.devices;
    const runtimeOptions = {
      hasShaderF16: inferencePlan.hasShaderF16,
      webgpuFp16Dtype: data.webgpuFp16Dtype,
      isIos: inferencePlan.isIos,
    };
    debug('inference-device-selection', {
      requestId,
      preference: data.devicePreference ?? 'auto',
      isIos: inferencePlan.isIos,
      hasShaderF16: inferencePlan.hasShaderF16,
      candidates: devices,
    });
    const targetDevice =
      data.type === 'transcribe-live-segment' && loadedModelId === data.modelId && loadedDevice
        ? loadedDevice
        : devices[0];

    if (data.type === 'load-model') {
      await getTranscriber(
        data.modelId, data.repository, targetDevice, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
      );
      debug('request-complete', {
        requestId, requestType: data.type, device: loadedDevice ?? 'wasm',
        pipelineGeneration: loadedPipelineGeneration,
        elapsedMs: Math.round(performance.now() - requestStartedAt),
      });
      workerContext.postMessage({ type: 'model-ready', modelId: data.modelId, device: loadedDevice ?? 'wasm' });
      return;
    }

    if (data.type === 'transcribe-live-segment') {
      let transcriber = await getTranscriber(
        data.modelId, data.repository, targetDevice, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
      );
      const switchLiveToWasm = async () => {
        debug('inference-fallback', {
          requestId, fallbackStage: 'live-transcription', fromDevice: loadedDevice ?? devices[0], toDevice: 'wasm',
          pipelineGenerationBeforeFallback: loadedPipelineGeneration,
        });
        transcriber = await getTranscriber(
          data.modelId, data.repository, 'wasm', data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
        );
      };

      const [liveResult] = await runSegmentsWithFallback(
        [{ audio: data.samples }],
        loadedDevice ?? devices[0],
        async (segment, device) => {
          if (device !== loadedDevice) {
            transcriber = await getTranscriber(
              data.modelId, data.repository, device, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
            );
          }

          const { language: resolvedLanguage, probed, fromCache } = await resolveLiveSegmentLanguage({
            requestedLanguage: data.language,
            utteranceId: data.utteranceId,
            isInterim: data.isInterim,
            cachedUtterance: cachedLiveUtteranceLanguage,
            probeLanguage: async () => {
              const probe = await detectWhisperLanguage(transcriber, segment.audio, device, {
                chunkLengthSeconds: data.chunkLengthSeconds,
                strideLengthSeconds: data.strideLengthSeconds,
              });
              const top = probe.candidates[0];
              const second = probe.candidates[1];
              debug('live-language-probe-complete', {
                requestId,
                segmentId: data.segmentId,
                utteranceId: data.utteranceId,
                isInterim: data.isInterim,
                detectedLanguage: probe.language ?? 'undetermined',
                topLanguage: top?.language,
                topProbability: top ? Number(top.probability.toFixed(4)) : undefined,
                secondLanguage: second?.language,
                secondProbability: second ? Number(second.probability.toFixed(4)) : undefined,
                device,
                pipelineGeneration: loadedPipelineGeneration,
              });
              return probe.language;
            },
          });

          if (data.language === null) {
            if (data.isInterim && resolvedLanguage) {
              cachedLiveUtteranceLanguage = { utteranceId: data.utteranceId, language: resolvedLanguage };
            } else if (!data.isInterim) {
              cachedLiveUtteranceLanguage = null;
            }
          }

          if (!resolvedLanguage) {
            return { text: '', language: undefined, probed, fromCache };
          }

          const model = transcriber.model;
          const originalGenerate = model.generate;
          model.generate = async function (options: Record<string, unknown>) {
            try {
              return await originalGenerate.call(this, options);
            } catch (error) {
              if (device === 'webgpu') throw new WebGpuInferenceError(error);
              throw error;
            }
          };
          try {
            const liveNumBeams = !data.isInterim && typeof data.numBeams === 'number' && data.numBeams > 1
              ? Math.min(5, Math.round(data.numBeams))
              : 1;
            const result = await transcriber(segment.audio, {
              language: resolvedLanguage,
              task: 'transcribe',
              chunk_length_s: data.chunkLengthSeconds,
              stride_length_s: data.strideLengthSeconds,
              no_repeat_ngram_size: WHISPER_NO_REPEAT_NGRAM_SIZE,
              ...(liveNumBeams > 1 ? { num_beams: liveNumBeams } : {}),
            });
            return {
              text: collapseRepetitionHallucinations(result.text ?? ''),
              language: data.language === null ? resolvedLanguage : undefined,
              probed,
              fromCache,
            };
          } catch (error) {
            if (isEmptyDecoderOutputError(error)) {
              return {
                text: '',
                language: data.language === null ? resolvedLanguage : undefined,
                probed,
                fromCache,
              };
            }
            throw error;
          } finally {
            model.generate = originalGenerate;
          }
        },
        switchLiveToWasm,
      );

      debug('live-segment-complete', {
        requestId,
        segmentId: data.segmentId,
        utteranceId: data.utteranceId,
        isInterim: data.isInterim,
        durationSeconds: Number((data.samples.length / data.sampleRate).toFixed(3)),
        language: data.language ?? liveResult.language ?? 'undetermined',
        languageProbed: liveResult.probed,
        languageFromCache: liveResult.fromCache,
        device: loadedDevice ?? 'wasm',
        pipelineGeneration: loadedPipelineGeneration,
        elapsedMs: Math.round(performance.now() - requestStartedAt),
        outputCharacterCount: liveResult.text.length,
      });

      workerContext.postMessage({
        type: 'live-transcript',
        segmentId: data.segmentId,
        utteranceId: data.utteranceId,
        isInterim: data.isInterim,
        startSeconds: data.startSeconds,
        endSeconds: data.endSeconds,
        text: liveResult.text,
        language: liveResult.language,
        device: loadedDevice ?? 'wasm',
      });
      return;
    }

    const timeOffsetSeconds = typeof data.timeOffsetSeconds === 'number' && Number.isFinite(data.timeOffsetSeconds)
      ? Math.max(0, data.timeOffsetSeconds)
      : 0;
    const isFinalWindow = data.isFinalWindow !== false;
    const windowDurationSeconds =
      typeof data.windowDurationSeconds === 'number' && Number.isFinite(data.windowDurationSeconds) && data.windowDurationSeconds > 0
        ? data.windowDurationSeconds
        : data.samples.length / data.sampleRate;

    debug('audio-input', {
      requestId, sampleRate: data.sampleRate, sampleCount: data.samples.length,
      durationSeconds: Number((data.samples.length / data.sampleRate).toFixed(3)),
      timeOffsetSeconds: Number(timeOffsetSeconds.toFixed(3)),
      isFinalWindow,
    });

    const {
      segments: timedSpeechSegments,
      speechScores,
      frameSamples: vadFrameSamples,
      vadDiagnostics,
    } = data.precomputedVad;

    debug('vad-complete', {
      requestId,
      vadSegments: vadDiagnostics,
      speechScoreCount: speechScores.length,
    });
    workerContext.postMessage({
      type: 'progress', progress: null,
      status: `Знайдено мовленнєвих сегментів: ${timedSpeechSegments.length}`,
    });
    const allCutRegions = splitLongSpeechRegions(timedSpeechSegments, speechScores, {
      maxSeconds: data.chunkLengthSeconds,
      minCutSeconds: data.minSpeechChunkSeconds,
      frameSeconds: vadFrameSamples / 16_000,
    }).map((region) => {
      const startSample = Math.max(0, Math.round(region.start * data.sampleRate));
      const endSample = Math.min(data.samples.length, Math.round(region.end * data.sampleRate));
      const audio = data.samples.subarray(startSample, endSample);
      const rms = summarizeAudioSegments([audio], data.sampleRate)[0].rms;
      return { ...region, audio, rms };
    });

    const { segmentsToTranscribe: cutRegions, carryOverOffsetSeconds } = splitTrailingBoundarySegments(
      allCutRegions,
      {
        windowDurationSeconds,
        isFinalWindow,
      },
    );
    const nextWindowStartSeconds =
      carryOverOffsetSeconds !== null ? timeOffsetSeconds + carryOverOffsetSeconds : null;

    debug('whisper-regions-prepared', {
      requestId,
      regionCount: cutRegions.length,
      deferredBoundaryOffset: carryOverOffsetSeconds,
      regions: cutRegions.map((region, index) => ({
        number: index + 1,
        startSeconds: Number(region.start.toFixed(3)),
        endSeconds: Number(region.end.toFixed(3)),
        durationSeconds: Number((region.audio.length / data.sampleRate).toFixed(3)),
        boundary: region.boundary,
        sourceSegmentIndex: region.sourceSegmentIndex,
      })),
    });

    if (cutRegions.length === 0) {
      workerContext.postMessage({
        type: 'transcript',
        text: '',
        device: loadedDevice ?? targetDevice,
        segments: [],
        nextWindowStartSeconds,
      });
      return;
    }

    let transcriber = await getTranscriber(
      data.modelId, data.repository, targetDevice, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
    );

    let numericProgressEnabled = true;
    const switchToWasm = async (fallbackStage: string) => {
      debug('inference-fallback', {
        requestId, fallbackStage, fromDevice: loadedDevice ?? devices[0], toDevice: 'wasm',
        pipelineGenerationBeforeFallback: loadedPipelineGeneration,
      });
      numericProgressEnabled = false;
      workerContext.postMessage({
        type: 'progress', progress: null,
        status: 'WebGPU помилка; завантаження WASM-моделі та продовження з поточного сегмента',
      });
      transcriber = await getTranscriber(
        data.modelId, data.repository, 'wasm', data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
      );
    };

    let languageRegions: Array<(typeof cutRegions)[number] & { language?: string }> = cutRegions;
    if (data.language === null) {
      languageRegions = await runSegmentsWithFallback(
        cutRegions,
        loadedDevice ?? 'wasm',
        async (region, device, index) => {
          const probeStartedAt = performance.now();
          if (device !== loadedDevice) transcriber = await getTranscriber(
            data.modelId, data.repository, device, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
          );
          debug('language-probe-start', {
            requestId, segmentNumber: index + 1, segmentCount: cutRegions.length,
            startSeconds: Number(region.start.toFixed(3)), endSeconds: Number(region.end.toFixed(3)),
            durationSeconds: Number((region.audio.length / data.sampleRate).toFixed(3)),
            rms: Number(region.rms.toFixed(5)),
            device, pipelineGeneration: loadedPipelineGeneration,
          });
          workerContext.postMessage({
            type: 'progress', progress: null,
            status: `Визначення мови сегмента ${index + 1} з ${cutRegions.length}`,
          });
          const probe = await detectWhisperLanguage(transcriber, region.audio, device, {
            chunkLengthSeconds: data.chunkLengthSeconds,
            strideLengthSeconds: data.strideLengthSeconds,
          });
          const top = probe.candidates[0];
          const second = probe.candidates[1];
          debug('language-probe-complete', {
            requestId, segmentNumber: index + 1, segmentCount: cutRegions.length,
            detectedLanguage: probe.language ?? 'undetermined',
            topLanguage: top?.language,
            topProbability: top ? Number(top.probability.toFixed(4)) : undefined,
            secondLanguage: second?.language,
            secondProbability: second ? Number(second.probability.toFixed(4)) : undefined,
            margin: top ? Number((top.probability - (second?.probability ?? 0)).toFixed(4)) : undefined,
            rms: Number(region.rms.toFixed(5)),
            device,
            pipelineGeneration: loadedPipelineGeneration,
            elapsedMs: Math.round(performance.now() - probeStartedAt),
          });
          return {
            ...region,
            language: probe.language ?? undefined,
          };
        },
        () => switchToWasm('language-detection'),
      );
    }

    const inferenceSegments = mergeSpeechRegions(
      languageRegions,
      data.samples,
      data.sampleRate,
      data.chunkLengthSeconds,
      { languageAware: data.language === null },
    );
    debug('language-merge-complete', {
      requestId, inputRegionCount: languageRegions.length, outputSegmentCount: inferenceSegments.length,
      segments: inferenceSegments.map((segment, index) => ({
        number: index + 1, startSeconds: Number(segment.start.toFixed(3)),
        endSeconds: Number(segment.end.toFixed(3)),
        durationSeconds: Number((segment.audio.length / data.sampleRate).toFixed(3)),
        language: segment.language ?? 'undetermined',
        sourceSegmentIndexes: segment.sourceSegmentIndexes,
        boundaries: segment.boundaries,
      })),
    });
    if (data.language === null) {
      workerContext.postMessage({
        type: 'progress', progress: null,
        status: `Auto: мову визначено для ${cutRegions.length} фрагментів; об’єднано до ${inferenceSegments.length}`,
      });
    }
    workerContext.postMessage({
      type: 'segment-diagnostics',
      vadSegments: vadDiagnostics,
      inferenceSegments: summarizeAudioSegments(inferenceSegments, data.sampleRate),
    });
    if (inferenceSegments.length === 0) {
      workerContext.postMessage({
        type: 'transcript',
        text: '',
        device: loadedDevice ?? 'wasm',
        segments: [],
        nextWindowStartSeconds,
      });
      return;
    }

    const totalChunks = inferenceSegments.reduce((count, segment) => count + estimateWhisperChunkCount(
      segment.audio.length, data.sampleRate, data.chunkLengthSeconds, data.strideLengthSeconds,
    ), 0);
    const reporter = createWhisperProgressReporter(totalChunks, (progress) => {
      workerContext.postMessage({
        type: 'progress',
        progress: numericProgressEnabled ? progress : null,
        status: numericProgressEnabled ? 'Розпізнавання мовлення' : 'Розпізнавання через WASM',
      });
    }, Math.min(transcriber.model.config.max_target_positions ?? 128, 128));

    const transcriptSegments = await runSegmentsWithFallback(
      inferenceSegments,
      loadedDevice ?? 'wasm',
      async (segment, device, index) => {
        const inferenceStartedAt = performance.now();
        if (device !== loadedDevice) transcriber = await getTranscriber(
          data.modelId, data.repository, device, data.wasmDtype, data.webgpuDtype, debug, runtimeOptions,
        );
        debug('transcription-segment-start', {
          requestId, segmentNumber: index + 1, segmentCount: inferenceSegments.length,
          startSeconds: Number(segment.start.toFixed(3)), endSeconds: Number(segment.end.toFixed(3)),
          durationSeconds: Number((segment.audio.length / data.sampleRate).toFixed(3)),
          language: data.language ?? segment.language ?? 'auto', device,
          pipelineGeneration: loadedPipelineGeneration,
        });
        workerContext.postMessage({
          type: 'progress', progress: null,
          status: `Розпізнавання сегмента ${index + 1} з ${inferenceSegments.length}${device === 'wasm' ? ' · WASM/CPU' : ' · WebGPU-профіль'}`,
        });

        const model = transcriber.model;
        const originalGenerate = model.generate;
        model.generate = async function (options: Record<string, unknown>) {
          const streamer = reporter.createStreamer();
          try {
            const result = await originalGenerate.call(this, { ...options, streamer });
            reporter.completeChunk();
            return result;
          } catch (error) {
            if (device === 'webgpu') throw new WebGpuInferenceError(error);
            throw error;
          }
        };
        const fileNumBeams = typeof data.numBeams === 'number' && data.numBeams > 1
          ? Math.min(5, Math.round(data.numBeams))
          : 1;
        try {
          const result = await transcriber(segment.audio, {
            language: data.language ?? segment.language ?? undefined,
            task: 'transcribe',
            chunk_length_s: data.chunkLengthSeconds,
            stride_length_s: data.strideLengthSeconds,
            no_repeat_ngram_size: WHISPER_NO_REPEAT_NGRAM_SIZE,
            ...(fileNumBeams > 1 ? { num_beams: fileNumBeams } : {}),
          });
          const segmentText = collapseRepetitionHallucinations(result.text ?? '');
          debug('transcription-segment-complete', {
            requestId, segmentNumber: index + 1, segmentCount: inferenceSegments.length,
            language: data.language ?? segment.language ?? 'auto', device,
            pipelineGeneration: loadedPipelineGeneration,
            elapsedMs: Math.round(performance.now() - inferenceStartedAt),
            outputCharacterCount: segmentText.length,
          });
          if (segmentText) {
            workerContext.postMessage({
              type: 'transcript-partial',
              segment: {
                start: segment.start + timeOffsetSeconds,
                end: segment.end + timeOffsetSeconds,
                text: segmentText,
                language: data.language === null ? segment.language : undefined,
              },
              completedSegments: index + 1,
              totalSegments: inferenceSegments.length,
              device,
            });
          }
          return {
            ...segment,
            start: segment.start + timeOffsetSeconds,
            end: segment.end + timeOffsetSeconds,
            text: segmentText,
          };
        } catch (error) {
          if (isEmptyDecoderOutputError(error)) {
            debug('transcription-segment-complete', {
              requestId, segmentNumber: index + 1, segmentCount: inferenceSegments.length,
              language: data.language ?? segment.language ?? 'auto', device,
              pipelineGeneration: loadedPipelineGeneration,
              elapsedMs: Math.round(performance.now() - inferenceStartedAt),
              outputCharacterCount: 0,
              emptyDecoderOutput: true,
            });
            return { ...segment, text: '' };
          }
          throw error;
        } finally {
          model.generate = originalGenerate;
        }
      },
      async () => {
        await switchToWasm('transcription');
      },
    );
    workerContext.postMessage({
      type: 'transcript',
      text: transcriptSegments.map((segment) => segment.text).filter(Boolean).join('\n'),
      device: loadedDevice ?? 'wasm',
      segments: transcriptSegments,
      nextWindowStartSeconds,
    });
    debug('request-complete', {
      requestId, requestType: data.type, device: loadedDevice ?? 'wasm',
      pipelineGeneration: loadedPipelineGeneration,
      elapsedMs: Math.round(performance.now() - requestStartedAt),
      outputSegmentCount: transcriptSegments.length,
      outputCharacterCount: transcriptSegments.reduce((sum, segment) => sum + segment.text.length, 0),
    });
  } catch (error) {
    debug('request-failed', {
      requestId, requestType: data.type,
      errorName: error instanceof Error ? error.name : 'UnknownError',
      elapsedMs: Math.round(performance.now() - requestStartedAt),
    });
    const message = error instanceof Error ? error.message : 'Невідома помилка розпізнавання.';
    if (data.type === 'transcribe-live-segment') {
      workerContext.postMessage({
        type: 'live-error',
        segmentId: data.segmentId,
        utteranceId: data.utteranceId,
        isInterim: data.isInterim,
        message,
      });
      return;
    }
    workerContext.postMessage({
      type: 'error',
      message,
    });
  }
};

async function detectWhisperLanguage(
  transcriber: PipelineWithWhisperModel,
  audio: Float32Array,
  device: InferenceDevice,
  settings: { chunkLengthSeconds: number; strideLengthSeconds: number },
): Promise<{ language: string | null; candidates: WhisperLanguageCandidate[] }> {
  let generatedOutput: unknown;
  let capturedCandidates: WhisperLanguageCandidate[] = [];
  const model = transcriber.model;
  const originalGenerate = model.generate;
  model.generate = async function (options: Record<string, unknown>) {
    const langToId =
      (options.generation_config as { lang_to_id?: Record<string, number> } | undefined)?.lang_to_id ??
      model.generation_config?.lang_to_id;
    const existingProcessors = options.logits_processor as unknown[] | { processors?: unknown[] } | undefined;
    const captureLanguageCandidates = (_inputIds: unknown, logits: { data?: ArrayLike<number>; dims?: number[] }) => {
      if (capturedCandidates.length === 0 && langToId && logits?.data) {
        const vocabSize = logits.dims?.at(-1);
        const firstBatchLogits =
          typeof vocabSize === 'number' && vocabSize > 0 && logits.data.length > vocabSize
            ? (ArrayBuffer.isView(logits.data) && 'subarray' in logits.data
              ? (logits.data as Float32Array).subarray(0, vocabSize)
              : Array.prototype.slice.call(logits.data, 0, vocabSize))
            : logits.data;
        capturedCandidates = extractWhisperLanguageCandidates(firstBatchLogits, langToId);
      }
      return logits;
    };
    const priorProcessors = Array.isArray(existingProcessors)
      ? existingProcessors
      : Array.isArray(existingProcessors?.processors)
        ? existingProcessors.processors
        : [];
    const logitsProcessor = [...priorProcessors, captureLanguageCandidates];
    try {
      generatedOutput = await originalGenerate.call(this, {
        ...options,
        max_new_tokens: 1,
        logits_processor: logitsProcessor,
      });
      return generatedOutput;
    } catch (error) {
      if (device === 'webgpu') throw new WebGpuInferenceError(error);
      throw error;
    }
  };

  try {
    await transcriber(audio, {
      task: 'transcribe',
      chunk_length_s: settings.chunkLengthSeconds,
      stride_length_s: settings.strideLengthSeconds,
      max_new_tokens: 1,
    });
  } finally {
    model.generate = originalGenerate;
  }

  const tokenLanguage = getWhisperLanguageCode(
    generatedOutput,
    (tokenIds, options) => transcriber.tokenizer.decode(tokenIds, options),
  );
  return {
    language: tokenLanguage ?? capturedCandidates[0]?.language ?? null,
    candidates: capturedCandidates,
  };
}
