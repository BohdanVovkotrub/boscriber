import {
  calculateSplitProgress,
  classifySplitError,
  DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS,
  DEFAULT_SPLIT_MACRO_BATCH_MAX_SEGMENTS,
  isWebGpuRuntimeError,
  planSplitMacroBatch,
} from './splitWhisperPlan.js';

function throwIfAborted(signal) {
  if (signal?.aborted) {
    throw new DOMException('Операцію скасовано.', 'AbortError');
  }
}

function waitWithAbort(ms, signal) {
  throwIfAborted(signal);
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, Math.max(0, ms));
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Операцію скасовано.', 'AbortError'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function createSessionWithInitBackoff(createFn, { phase, signal, backoffMs, telemetry, onTrace }) {
  const schedule = Array.isArray(backoffMs) ? backoffMs : [];
  for (let attempt = 0; ; attempt += 1) {
    throwIfAborted(signal);
    try {
      return await createFn();
    } catch (error) {
      const classification = classifySplitError(error, { stage: 'session-init' });
      if (classification.kind === 'session-init-oom' && attempt < schedule.length) {
        const waitMs = Math.max(0, Number(schedule[attempt]) || 0);
        telemetry.retries += 1;
        onTrace?.('split:session-init-backoff', {
          phase,
          attempt: attempt + 1,
          waitMs,
          message: error instanceof Error ? error.message : String(error ?? ''),
        });
        await waitWithAbort(waitMs, signal);
        continue;
      }
      throw error;
    }
  }
}

/**
 * Dependency-injected two-phase Split Whisper orchestrator.
 *
 * Strictly enforces the core memory invariant:
 *   NEVER holds an Encoder session and a Decoder session alive at the same time.
 *
 * Lifecycle per macro-batch:
 *   1. Spawn Encoder Worker -> encode segments -> store Float16 hidden states on disk (OPFS) -> dispose & close Encoder.
 *   2. Spawn Decoder Worker -> read each hidden state -> decode (incl. Auto language probe on same tensor)
 *      -> await `onSegmentDecoded` (persist History checkpoint) -> delete segment hidden state -> dispose & close Decoder.
 *   3. Move to next macro-batch.
 *
 * Controlled error recovery:
 *   - Session-init OOM or storage quota errors do NOT perform futile batch-shrink retries.
 *   - Segment-inference OOM silently disposes the worker, shrinks macro-batch size to 1,
 *     and performs at most ONE clean retry for the current segment without resetting progress.
 */
export async function runSplitWhisperOrchestrator({
  segments = [],
  totalAudioSeconds = 0,
  initialCompletedAudioSeconds = 0,
  initialProgress = null,
  language = null,
  numBeams = 1,
  allowEncoderWasmFallback = false,
  encoderWasmCooldownSegments = 2,
  maxConsecutiveWebGpuFailures = 3,
  sessionInitOomBackoffMs = [],
  maxBatchSegments = DEFAULT_SPLIT_MACRO_BATCH_MAX_SEGMENTS,
  encoderMaxSegmentsPerWorker,
  maxBatchAudioSeconds = DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS,
  store,
  createEncoderSession,
  createDecoderSession,
  signal,
  onProgress,
  onStatus,
  onSegmentDecoded,
  onTrace,
} = {}) {
  if (!store || typeof store.deleteSegment !== 'function' || typeof store.cleanupSession !== 'function') {
    throw new TypeError('runSplitWhisperOrchestrator requires a valid hidden-state store.');
  }
  if (typeof createEncoderSession !== 'function' || typeof createDecoderSession !== 'function') {
    throw new TypeError('runSplitWhisperOrchestrator requires createEncoderSession and createDecoderSession.');
  }

  const telemetry = {
    segmentsTotal: Array.isArray(segments) ? segments.length : 0,
    segmentsDecoded: 0,
    batchesExecuted: 0,
    retries: 0,
    encoderFallbacks: 0,
    encoderWebGpuRecoveries: 0,
    hiddenStateBytesTotal: 0,
    encoderInitMs: 0,
    encoderRunMs: 0,
    encoderDisposeMs: 0,
    decoderInitMs: 0,
    decoderRunMs: 0,
    decoderDisposeMs: 0,
  };

  if (!Array.isArray(segments) || segments.length === 0) {
    return { decodedSegments: [], lastProgress: initialProgress, telemetry };
  }

  let currentMaxBatchSegments = Math.min(
    Math.max(1, Math.floor(maxBatchSegments)),
    Math.max(1, Math.floor(store.maxSafeBatchSegments ?? 1)),
  );
  let lastProgress = initialProgress;
  let completedAudioSeconds = Math.max(0, Number(initialCompletedAudioSeconds) || 0);
  const decodedSegments = [];
  let cursorIndex = 0;
  const safeCooldownBase = Math.max(1, Math.floor(encoderWasmCooldownSegments));
  const safeMaxConsecutiveFailures = Math.max(1, Math.floor(maxConsecutiveWebGpuFailures));
  let encoderWasmCooldownRemaining = 0;
  let consecutiveWebGpuFailures = 0;
  let permanentWasmFallback = false;
  let pendingWebGpuRecovery = false;

  const emitProgress = (baseCompletedSeconds, batchAudioSeconds, phase, phaseFraction) => {
    const nextPct = calculateSplitProgress({
      completedAudioSeconds: baseCompletedSeconds,
      batchAudioSeconds,
      totalAudioSeconds,
      phase,
      phaseFraction,
      previousProgress: lastProgress,
    });
    lastProgress = nextPct;
    if (nextPct !== null) {
      onProgress?.(nextPct);
    }
  };

  try {
    while (cursorIndex < segments.length) {
      throwIfAborted(signal);

      const batch = planSplitMacroBatch(segments, {
        startIndex: cursorIndex,
        maxSegments: currentMaxBatchSegments,
        maxAudioSeconds: maxBatchAudioSeconds,
      });
      if (batch.items.length === 0) break;

      let batchRetried = false;
      let batchCompleted = false;
      let localStartOffset = 0;

      while (!batchCompleted) {
        throwIfAborted(signal);
        const remainingItems = batch.items.slice(localStartOffset);
        if (remainingItems.length === 0) {
          batchCompleted = true;
          break;
        }

        const effectiveBatch =
          batchRetried && remainingItems.length > 1
            ? {
                items: remainingItems.slice(0, 1),
                batchAudioSeconds: Math.max(0, (remainingItems[0].end ?? 0) - (remainingItems[0].start ?? 0)),
              }
            : {
                items: remainingItems,
                batchAudioSeconds: remainingItems.reduce(
                  (sum, s) => sum + Math.max(0, (s.end ?? 0) - (s.start ?? 0)),
                  0,
                ),
              };

        /** @type {Array<{ segment: any; segmentId: string; dims: [number, number, number]; storedInOpfs: boolean; fallbackBuffer?: ArrayBuffer }>} */
        const encodedEntries = [];
        const batchStartCompletedSeconds = completedAudioSeconds;
        let activePhase = 'encoder';
        let activeStage = 'session-init';
        const safeEncoderPerWorker = Math.min(
          effectiveBatch.items.length,
          Math.max(
            1,
            Math.floor(
              Number.isInteger(encoderMaxSegmentsPerWorker) && encoderMaxSegmentsPerWorker > 0
                ? encoderMaxSegmentsPerWorker
                : effectiveBatch.items.length,
            ),
          ),
        );
        let encoder = null;
        let decoder = null;

        try {
          onTrace?.('split:batch-start', {
            batchNumber: telemetry.batchesExecuted + 1,
            segments: effectiveBatch.items.length,
            encoderPerWorker: safeEncoderPerWorker,
            audioSec: Number(effectiveBatch.batchAudioSeconds.toFixed(1)),
            retried: batchRetried,
          });
          // ==================== PHASE 1: ENCODER ONLY ====================
          // When encoderMaxSegmentsPerWorker=1 (e.g. iOS WebGPU) and maxBatchSegments=6 (OPFS),
          // each segment gets its own fresh disposable WebGPU Encoder Worker (0 bucket leak),
          // writing 2.2 MB Float16 to OPFS, before ONE WASM Decoder Worker decodes the whole batch.
          onStatus?.('Кодування аудіосегментів');
          activePhase = 'encoder';
          let encOffset = 0;
          while (encOffset < effectiveBatch.items.length) {
            throwIfAborted(signal);
            const encSlice = effectiveBatch.items.slice(encOffset, encOffset + safeEncoderPerWorker);
            const useWasmOverrideThisSlice = permanentWasmFallback || encoderWasmCooldownRemaining > 0;
            const sliceEncodedEntries = [];

            try {
              activeStage = 'session-init';
              const encInitStart = performance.now();
              encoder = await createSessionWithInitBackoff(
                () =>
                  createEncoderSession({
                    signal,
                    onDownloadProgress: (pct) => onProgress?.(pct, 'model-download'),
                    executionProviderOverride: useWasmOverrideThisSlice ? 'wasm' : undefined,
                  }),
                {
                  phase: 'encoder',
                  signal,
                  backoffMs: sessionInitOomBackoffMs,
                  telemetry,
                  onTrace,
                },
              );
              telemetry.encoderInitMs += Math.round(performance.now() - encInitStart);
              throwIfAborted(signal);

              activeStage = 'inference';
              for (let i = 0; i < encSlice.length; i += 1) {
                throwIfAborted(signal);
                const seg = encSlice[i];
                const segmentId = seg.id ?? `seg-${cursorIndex + localStartOffset + encOffset + i}`;
                const encResult = await encoder.encodeSegment({
                  segmentId,
                  samples: seg.audio,
                });
                telemetry.encoderRunMs += Number(encResult.elapsedMs) || 0;
                telemetry.hiddenStateBytesTotal += Number(encResult.byteLength) || 0;
                sliceEncodedEntries.push({
                  segment: seg,
                  segmentId,
                  dims: encResult.dims,
                  storedInOpfs: Boolean(encResult.storedInOpfs),
                  fallbackBuffer: encResult.fallbackBuffer,
                });
                emitProgress(
                  batchStartCompletedSeconds,
                  effectiveBatch.batchAudioSeconds,
                  'encode',
                  (encodedEntries.length + sliceEncodedEntries.length) / effectiveBatch.items.length,
                );
              }

              // Strict invariant: dispose Encoder Worker completely BEFORE creating next Encoder or Decoder.
              if (!useWasmOverrideThisSlice) {
                if (pendingWebGpuRecovery) {
                  telemetry.encoderWebGpuRecoveries += 1;
                  pendingWebGpuRecovery = false;
                  onTrace?.('split:encoder-ep-recovered', { ep: 'webgpu' });
                }
                consecutiveWebGpuFailures = 0;
              } else if (!permanentWasmFallback && encoderWasmCooldownRemaining > 0) {
                encoderWasmCooldownRemaining -= 1;
                if (encoderWasmCooldownRemaining === 0) {
                  pendingWebGpuRecovery = true;
                  onTrace?.('split:encoder-ep-cooldown-done', { nextEp: 'webgpu' });
                }
              }
              onTrace?.('split:encoder-dispose-start', { encoded: sliceEncodedEntries.length });
              const encDisposeStart = performance.now();
              await encoder.dispose();
              encoder = null;
              const encDisposeMs = Math.round(performance.now() - encDisposeStart);
              telemetry.encoderDisposeMs += encDisposeMs;
              onTrace?.('split:encoder-dispose-done', { ms: encDisposeMs });
              throwIfAborted(signal);

              encodedEntries.push(...sliceEncodedEntries);
              encOffset += encSlice.length;
            } catch (encError) {
              if (encoder) {
                await encoder.dispose().catch(() => {});
                encoder = null;
              }
              for (const partialEntry of sliceEncodedEntries) {
                await store.deleteSegment(partialEntry.segmentId).catch(() => {});
              }

              const encErrStage =
                encError &&
                typeof encError === 'object' &&
                'splitStage' in encError &&
                typeof encError.splitStage === 'string'
                  ? encError.splitStage
                  : activeStage;
              const encClassification = classifySplitError(encError, { stage: encErrStage });

              // Seamless WebGPU -> WASM cooldown fallback for THIS encoder slice without losing prior OPFS entries.
              if (
                allowEncoderWasmFallback &&
                !useWasmOverrideThisSlice &&
                encClassification.kind !== 'abort' &&
                isWebGpuRuntimeError(encError)
              ) {
                consecutiveWebGpuFailures += 1;
                telemetry.encoderFallbacks += 1;
                pendingWebGpuRecovery = false;
                if (consecutiveWebGpuFailures >= safeMaxConsecutiveFailures) {
                  permanentWasmFallback = true;
                  encoderWasmCooldownRemaining = 0;
                } else {
                  encoderWasmCooldownRemaining = safeCooldownBase * consecutiveWebGpuFailures;
                }
                onTrace?.('split:encoder-ep-fallback', {
                  from: 'webgpu',
                  to: 'wasm',
                  stage: encErrStage,
                  cooldownSegments: permanentWasmFallback ? -1 : encoderWasmCooldownRemaining,
                  consecutiveFailures: consecutiveWebGpuFailures,
                  message: encError instanceof Error ? encError.message : String(encError ?? ''),
                });
                continue;
              }
              throw encError;
            }
          }

          // ==================== PHASE 2: DECODER ONLY ====================
          onStatus?.('Розпізнавання тексту');
          activePhase = 'decoder';
          activeStage = 'session-init';
          const decInitStart = performance.now();
          decoder = await createSessionWithInitBackoff(
            () =>
              createDecoderSession({
                signal,
                onDownloadProgress: (pct) => onProgress?.(pct, 'model-download'),
              }),
            {
              phase: 'decoder',
              signal,
              backoffMs: sessionInitOomBackoffMs,
              telemetry,
              onTrace,
            },
          );
          telemetry.decoderInitMs += Math.round(performance.now() - decInitStart);
          throwIfAborted(signal);

          activeStage = 'inference';
          const safeBatchAudioSeconds = Math.max(0.1, effectiveBatch.batchAudioSeconds);
          let decodedBatchAudioSeconds = 0;
          for (let i = 0; i < encodedEntries.length; i += 1) {
            throwIfAborted(signal);
            const entry = encodedEntries[i];
            const segDur = Math.max(0, (entry.segment.end ?? 0) - (entry.segment.start ?? 0));
            const segWeight = effectiveBatch.batchAudioSeconds > 0
              ? segDur / safeBatchAudioSeconds
              : 1 / Math.max(1, encodedEntries.length);
            const decodedStartFraction = effectiveBatch.batchAudioSeconds > 0
              ? decodedBatchAudioSeconds / safeBatchAudioSeconds
              : i / Math.max(1, encodedEntries.length);

            const decResult = await decoder.decodeSegment({
              segmentId: entry.segmentId,
              language,
              numBeams,
              fallbackBuffer: entry.fallbackBuffer,
              fallbackDims: entry.fallbackBuffer ? entry.dims : undefined,
              onTokenProgress: (tokenCount) => {
                const segFrac = Math.min(0.95, tokenCount / 128);
                emitProgress(
                  batchStartCompletedSeconds,
                  effectiveBatch.batchAudioSeconds,
                  'decode',
                  Math.min(1, decodedStartFraction + segWeight * segFrac),
                );
              },
            });
            telemetry.decoderRunMs += Number(decResult.elapsedMs) || 0;
            // Release single-segment fallback reference immediately
            entry.fallbackBuffer = undefined;

            const segOut = {
              start: entry.segment.absoluteStart ?? entry.segment.start,
              end: entry.segment.absoluteEnd ?? entry.segment.end,
              text: String(decResult.text ?? '').trim(),
              language: decResult.language,
            };

            if (segOut.text) {
              decodedSegments.push(segOut);
            }
            // Wait for parent persistence (History checkpoint) BEFORE deleting disk hidden state.
            await onSegmentDecoded?.(segOut);
            onTrace?.('split:segment-persisted', { segmentId: entry.segmentId, chars: segOut.text.length });
            await store.deleteSegment(entry.segmentId);
            onTrace?.('split:segment-deleted', { segmentId: entry.segmentId });

            completedAudioSeconds += segDur;
            decodedBatchAudioSeconds += segDur;
            localStartOffset += 1;
            telemetry.segmentsDecoded += 1;

            const decodedEndFraction = effectiveBatch.batchAudioSeconds > 0
              ? Math.min(1, decodedBatchAudioSeconds / safeBatchAudioSeconds)
              : (i + 1) / Math.max(1, encodedEntries.length);
            emitProgress(
              batchStartCompletedSeconds,
              effectiveBatch.batchAudioSeconds,
              'decode',
              decodedEndFraction,
            );
          }

          onTrace?.('split:decoder-dispose-start', { batchNumber: telemetry.batchesExecuted + 1 });
          const decDisposeStart = performance.now();
          await decoder.dispose();
          decoder = null;
          const decDisposeMs = Math.round(performance.now() - decDisposeStart);
          telemetry.decoderDisposeMs += decDisposeMs;
          onTrace?.('split:decoder-dispose-done', { ms: decDisposeMs });

          telemetry.batchesExecuted += 1;
          if (localStartOffset >= batch.items.length) {
            batchCompleted = true;
          }
        } catch (error) {
          // Ensure no heavy worker leaks on any error path
          if (encoder) {
            await encoder.dispose().catch(() => {});
            encoder = null;
          }
          if (decoder) {
            await decoder.dispose().catch(() => {});
            decoder = null;
          }
          // Clean up any encoded-but-undecoded hidden states from this failed attempt
          for (const entry of encodedEntries) {
            await store.deleteSegment(entry.segmentId).catch(() => {});
          }

          const errorStage =
            error && typeof error === 'object' && 'splitStage' in error && typeof error.splitStage === 'string'
              ? error.splitStage
              : activeStage;
          const classification = classifySplitError(error, { stage: errorStage });

          // Silent controlled recovery: ONLY for segment-inference OOM, at most ONCE per batch,
          // shrinking macro-batch size to 1 segment without alerting the user or losing prior text.
          if (classification.retryableWithSmallerBatch && !batchRetried) {
            batchRetried = true;
            currentMaxBatchSegments = 1;
            telemetry.retries += 1;
            onTrace?.('split:retry-smaller-batch', {
              stage: errorStage,
              kind: classification.kind,
              message: error instanceof Error ? error.message : String(error ?? ''),
            });
            continue;
          }

          onTrace?.('split:batch-error', {
            stage: errorStage,
            kind: classification.kind,
            message: error instanceof Error ? error.message : String(error ?? ''),
          });
          throw error;
        }
      }

      cursorIndex = batch.nextIndex;
    }

    return { decodedSegments, lastProgress, telemetry };
  } finally {
    await store.cleanupSession().catch(() => {});
  }
}
