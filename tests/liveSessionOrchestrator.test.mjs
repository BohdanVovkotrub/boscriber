import assert from 'node:assert/strict';
import test from 'node:test';
import { startOrchestratedLiveSession } from '../src/app/liveSessionOrchestrator.js';

function makeAudio(seconds, sampleRate = 16_000) {
  return new Float32Array(Math.round(seconds * sampleRate));
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test('Live starts microphone before model load and buffers early utterances in FIFO order without loss', async () => {
  const order = [];
  const modelDeferred = createDeferred();
  let captureCallbacks = null;
  let captureStopped = false;
  const finalizedTexts = [];

  const session = await startOrchestratedLiveSession({
    startCapture: async (callbacks) => {
      order.push('mic-requested');
      captureCallbacks = callbacks;
      return {
        activeVadEngine: 'energy',
        stop: async () => {
          captureStopped = true;
        },
      };
    },
    ensureModelLoaded: async () => {
      order.push('model-load-started');
      return modelDeferred.promise;
    },
    transcribeSegment: async (task, device) => {
      order.push(`transcribe:${task.utteranceId}:${device}`);
      return {
        utteranceId: task.utteranceId,
        isInterim: false,
        startSeconds: task.startSeconds,
        endSeconds: task.endSeconds,
        text: `phrase-${task.utteranceId}`,
        device,
      };
    },
    onFinalResult: (result) => {
      finalizedTexts.push(result.text);
    },
  });

  // Microphone must have started before model load was even triggered.
  assert.equal(order[0], 'mic-requested');
  assert.equal(order[1], 'model-load-started');

  // Two phrases arrive BEFORE model finishes preparing.
  captureCallbacks.onUtteranceFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 1.5, audio: makeAudio(1.5) });
  captureCallbacks.onUtteranceFinal({ utteranceId: 2, startSeconds: 1.8, endSeconds: 3.0, audio: makeAudio(1.2) });
  assert.equal(finalizedTexts.length, 0);
  assert.equal(session.getPendingCount(), 2);

  // Now model becomes ready; both buffered phrases must process in FIFO order.
  modelDeferred.resolve('wasm');
  await session.stop();

  assert.equal(captureStopped, true);
  assert.deepEqual(finalizedTexts, ['phrase-1', 'phrase-2']);
  assert.deepEqual(order.slice(2), ['transcribe:1:wasm', 'transcribe:2:wasm']);
});

test('Live does NOT load model when microphone permission is denied', async () => {
  let modelLoadCalls = 0;

  await assert.rejects(
    () =>
      startOrchestratedLiveSession({
        startCapture: async () => {
          throw new Error('Доступ до мікрофона заборонено.');
        },
        ensureModelLoaded: async () => {
          modelLoadCalls += 1;
          return 'wasm';
        },
        transcribeSegment: async () => {
          throw new Error('should not transcribe');
        },
      }),
    /Доступ до мікрофона заборонено/,
  );

  assert.equal(modelLoadCalls, 0);
});

test('Live cleanly stops microphone and clears queue when model loading fails', async () => {
  const modelDeferred = createDeferred();
  const fatalDeferred = createDeferred();
  let captureCallbacks = null;
  let captureStopped = false;

  const session = await startOrchestratedLiveSession({
    startCapture: async (callbacks) => {
      captureCallbacks = callbacks;
      return {
        activeVadEngine: 'silero',
        stop: async () => {
          captureStopped = true;
        },
      };
    },
    ensureModelLoaded: () => modelDeferred.promise,
    transcribeSegment: async () => {
      throw new Error('should not run');
    },
    onFatalError: (error) => {
      fatalDeferred.resolve(error);
    },
  });

  captureCallbacks.onUtteranceFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 1, audio: makeAudio(1) });
  assert.equal(session.getPendingCount(), 1);

  modelDeferred.reject(new Error('Помилка мережі при завантаженні'));
  const fatalError = await fatalDeferred.promise;

  assert.match(fatalError.message, /Помилка мережі/);
  assert.equal(captureStopped, true);
  assert.equal(session.getPendingCount(), 0);
});

test('Live preserves interim text until matching final result and drains every queued utterance on Stop', async () => {
  const interimHistory = [];
  const finalTexts = [];
  const task1Gate = createDeferred();
  let captureCallbacks = null;

  const session = await startOrchestratedLiveSession({
    startCapture: async (callbacks) => {
      captureCallbacks = callbacks;
      return {
        activeVadEngine: 'silero',
        stop: async () => {
          // Simulate VAD flushing an in-progress final utterance when Stop is pressed.
          callbacks.onUtteranceFinal({ utteranceId: 2, startSeconds: 2.0, endSeconds: 3.5, audio: makeAudio(1.5) });
        },
      };
    },
    ensureModelLoaded: async () => 'webgpu',
    transcribeSegment: async (task, device) => {
      if (task.isInterim) {
        return {
          utteranceId: task.utteranceId,
          isInterim: true,
          startSeconds: task.startSeconds,
          endSeconds: task.endSeconds,
          text: 'interim-1',
          device,
        };
      }
      if (task.utteranceId === 1) {
        await task1Gate.promise;
      }
      return {
        utteranceId: task.utteranceId,
        isInterim: false,
        startSeconds: task.startSeconds,
        endSeconds: task.endSeconds,
        text: `final-${task.utteranceId}`,
        device,
      };
    },
    onInterimChange: (text) => {
      interimHistory.push(text);
    },
    onFinalResult: (result) => {
      finalTexts.push(result.text);
    },
  });

  // Let model ready microtask settle.
  await new Promise((r) => setTimeout(r, 0));

  captureCallbacks.onUtteranceInterim({ utteranceId: 1, startSeconds: 0, endSeconds: 1.3, audio: makeAudio(1.3) });
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(interimHistory, ['interim-1']);

  // Finalizing utterance 1 must NOT wipe interim text before final result actually arrives.
  captureCallbacks.onUtteranceFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 1.8, audio: makeAudio(1.8) });
  assert.deepEqual(interimHistory, ['interim-1']);

  // Press Stop while utterance 1 is still processing; stop() also flushes utterance 2.
  const stopPromise = session.stop();
  task1Gate.resolve();
  await stopPromise;

  assert.deepEqual(finalTexts, ['final-1', 'final-2']);
  assert.equal(interimHistory[interimHistory.length - 1], '');
});

test('Live enforces bounded pre-ready audio buffer and cleanly isolates repeated sessions', async () => {
  const modelDeferred = createDeferred();
  let bufferNotice = '';
  let captureCallbacks = null;
  const session1Results = [];

  const session1 = await startOrchestratedLiveSession({
    maxBufferedSeconds: 3,
    startCapture: async (callbacks) => {
      captureCallbacks = callbacks;
      return { activeVadEngine: 'energy', stop: async () => {} };
    },
    ensureModelLoaded: () => modelDeferred.promise,
    transcribeSegment: async (task, device) => ({
      utteranceId: task.utteranceId,
      isInterim: false,
      startSeconds: task.startSeconds,
      endSeconds: task.endSeconds,
      text: `s1-${task.utteranceId}`,
      device,
    }),
    onFinalResult: (r) => session1Results.push(r.text),
    onBufferLimitReached: (msg) => {
      bufferNotice = msg;
    },
  });

  captureCallbacks.onUtteranceFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 2, audio: makeAudio(2) });
  // Second utterance pushes total to 4s > 3s cap.
  captureCallbacks.onUtteranceFinal({ utteranceId: 2, startSeconds: 2, endSeconds: 4, audio: makeAudio(2) });
  assert.match(bufferNotice, /ліміту пам’яті/i);
  assert.equal(session1.getPendingCount(), 1);

  modelDeferred.resolve('wasm');
  await session1.stop();
  assert.deepEqual(session1Results, ['s1-1']);

  // Second Live session starts completely clean with no leftovers from session 1.
  const session2Results = [];
  let s2Callbacks = null;
  const session2 = await startOrchestratedLiveSession({
    startCapture: async (callbacks) => {
      s2Callbacks = callbacks;
      return { activeVadEngine: 'energy', stop: async () => {} };
    },
    ensureModelLoaded: async () => 'wasm',
    transcribeSegment: async (task, device) => ({
      utteranceId: task.utteranceId,
      isInterim: false,
      startSeconds: task.startSeconds,
      endSeconds: task.endSeconds,
      text: `s2-${task.utteranceId}`,
      device,
    }),
    onFinalResult: (r) => session2Results.push(r.text),
  });

  s2Callbacks.onUtteranceFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 1, audio: makeAudio(1) });
  await session2.stop();
  assert.deepEqual(session2Results, ['s2-1']);
});
