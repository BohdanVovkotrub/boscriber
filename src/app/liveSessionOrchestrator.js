import { createLiveTranscriptionQueue } from '../features/transcription/liveQueue.js';

export const DEFAULT_MAX_LIVE_BUFFERED_SECONDS = 120;

function createDeferredGate() {
  let resolveGate;
  let rejectGate;
  let settled = false;
  const promise = new Promise((resolve, reject) => {
    resolveGate = (value) => {
      if (settled) return;
      settled = true;
      resolve(value);
    };
    rejectGate = (error) => {
      if (settled) return;
      settled = true;
      reject(error);
    };
  });
  // Prevent unhandledRejection warnings if a session aborts before any queued task awaits the gate.
  promise.catch(() => {});
  return {
    promise,
    resolve: resolveGate,
    reject: rejectGate,
    isSettled: () => settled,
  };
}

/**
 * Orchestrates a single Live session with strict ordering:
 * 1) Creates the model-readiness gate and FIFO queue BEFORE microphone capture starts (zero race).
 * 2) Requests microphone permission and begins capture IMMEDIATELY.
 *    If microphone permission is denied, `ensureModelLoaded` is never called.
 * 3) Starts model preparation in parallel; utterances are buffered in FIFO order up to
 *    `maxBufferedSeconds` so early speech is never lost and memory stays bounded.
 * 4) Preserves interim text until its matching finalized utterance arrives.
 * 5) On `stop()`, flushes active speech and waits for every queued utterance to finalize.
 */
export async function startOrchestratedLiveSession({
  sampleRate = 16_000,
  maxBufferedSeconds = DEFAULT_MAX_LIVE_BUFFERED_SECONDS,
  startCapture,
  ensureModelLoaded,
  transcribeSegment,
  onModelStateChange = () => {},
  onFinalResult = () => {},
  onInterimChange = () => {},
  onQueueChange = () => {},
  onDeviceChange = () => {},
  onVadFallback = () => {},
  onBufferLimitReached = () => {},
  onSegmentError = () => {},
  onFatalError = () => {},
  onAutoStopped = () => {},
}) {
  const modelGate = createDeferredGate();
  let modelReady = false;
  let aborted = false;
  let stopPromise = null;
  let captureHandle = null;
  let pendingBufferedSeconds = 0;
  let activeInterimUtteranceId = null;

  const queue = createLiveTranscriptionQueue({
    interimEnabled: false,
    runTask: async (task) => {
      const device = await modelGate.promise;
      if (aborted) {
        throw new Error('Live-сесію скасовано.');
      }
      return transcribeSegment(task, device);
    },
    onInterimResult: (result) => {
      if (aborted) return;
      onDeviceChange(result.device);
      if (result.device !== 'webgpu') {
        queue.setInterimEnabled(false);
        activeInterimUtteranceId = null;
        onInterimChange('');
        return;
      }
      activeInterimUtteranceId = result.utteranceId;
      onInterimChange(result.text);
    },
    onFinalResult: (result, task) => {
      if (aborted) return;
      const taskDuration = task?.audio ? task.audio.length / sampleRate : 0;
      pendingBufferedSeconds = Math.max(0, pendingBufferedSeconds - taskDuration);
      onDeviceChange(result.device);
      if (result.device !== 'webgpu' && queue.isInterimEnabled()) {
        queue.setInterimEnabled(false);
      }
      if (activeInterimUtteranceId !== null && result.utteranceId >= activeInterimUtteranceId) {
        activeInterimUtteranceId = null;
        onInterimChange('');
      }
      onFinalResult(result);
    },
    onQueueChange: (state) => {
      if (!aborted) {
        onQueueChange(state);
      }
    },
    onError: (error) => {
      if (!aborted) {
        onSegmentError(error);
      }
    },
  });

  function stopSession({ drainQueue = true } = {}) {
    if (!drainQueue) {
      queue.cancel();
    }
    if (stopPromise) {
      return stopPromise;
    }

    stopPromise = (async () => {
      const handle = captureHandle;
      captureHandle = null;

      if (handle) {
        await handle.stop().catch(() => {});
      }

      if (drainQueue && !aborted) {
        await queue.waitUntilIdle();
      } else {
        queue.cancel();
      }

      activeInterimUtteranceId = null;
      onInterimChange('');
      pendingBufferedSeconds = 0;
    })();

    return stopPromise;
  }

  // Step 1: Request microphone & start audio capture IMMEDIATELY before touching the model.
  try {
    captureHandle = await startCapture({
      isInterimEnabled: () => modelReady && queue.isInterimEnabled(),
      onUtteranceFinal: (payload) => {
        if (aborted) return;
        const durationSeconds = payload.audio.length / sampleRate;
        if (pendingBufferedSeconds + durationSeconds > maxBufferedSeconds) {
          onBufferLimitReached(
            'Досягнуто ліміту пам’яті очікування під час підготовки. Запис зупинено — записані фрази обробляються.',
          );
          void stopSession({ drainQueue: true }).finally(() => {
            onAutoStopped();
          });
          return;
        }
        pendingBufferedSeconds += durationSeconds;
        // Keep interim text visible until the matching final utterance resolves in `onFinalResult`.
        queue.enqueueFinal(payload);
      },
      onUtteranceInterim: (payload) => {
        if (aborted || !modelReady) return;
        queue.requestInterim(payload);
      },
      onUtteranceDiscard: (utteranceId) => {
        if (activeInterimUtteranceId === utteranceId) {
          activeInterimUtteranceId = null;
          onInterimChange('');
        }
      },
      onVadFallback,
      onInterrupted: (reason) => {
        void stopSession({ drainQueue: true }).finally(() => {
          onAutoStopped(reason);
        });
      },
    });
  } catch (micError) {
    aborted = true;
    modelGate.reject(micError);
    queue.cancel();
    throw micError;
  }

  // Step 2: Now that microphone capture is live and buffering, prepare the model in parallel.
  onModelStateChange('preparing');
  Promise.resolve()
    .then(() => ensureModelLoaded())
    .then((device) => {
      if (aborted) return;
      modelReady = true;
      onDeviceChange(device);
      queue.setInterimEnabled(device === 'webgpu');
      onModelStateChange('ready');
      modelGate.resolve(device);
    })
    .catch((modelError) => {
      if (aborted) return;
      aborted = true;
      onModelStateChange('error');
      modelGate.reject(modelError);
      const err = modelError instanceof Error
        ? modelError
        : new Error('Не вдалося підготувати розпізнавання.');
      void stopSession({ drainQueue: false }).finally(() => {
        onFatalError(err);
      });
    });

  return {
    activeVadEngine: captureHandle.activeVadEngine,
    stop: () => stopSession({ drainQueue: true }),
    abort: () => {
      aborted = true;
      modelGate.reject(new Error('Live-сесію скасовано.'));
      return stopSession({ drainQueue: false });
    },
    getPendingCount: () => queue.getPendingFinalCount(),
  };
}
