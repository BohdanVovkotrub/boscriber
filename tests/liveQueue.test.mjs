import assert from 'node:assert/strict';
import test from 'node:test';
import { createLiveTranscriptionQueue } from '../src/features/transcription/liveQueue.js';

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test('processes finalized live utterances sequentially in FIFO order and drains on idle', async () => {
  const started = [];
  const finals = [];
  const deferreds = [createDeferred(), createDeferred()];

  const queue = createLiveTranscriptionQueue({
    interimEnabled: false,
    runTask: (task) => {
      started.push(task.utteranceId);
      return deferreds[task.utteranceId - 1].promise;
    },
    onFinalResult: (result) => finals.push(result),
  });

  queue.enqueueFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 3, audio: new Float32Array(4) });
  queue.enqueueFinal({ utteranceId: 2, startSeconds: 4, endSeconds: 7, audio: new Float32Array(4) });

  assert.deepEqual(started, [1]);
  assert.equal(queue.getPendingFinalCount(), 2);

  const idlePromise = queue.waitUntilIdle();
  deferreds[0].resolve({ text: 'перша фраза' });
  await new Promise((r) => setTimeout(r, 0));

  assert.deepEqual(started, [1, 2]);
  assert.equal(queue.getPendingFinalCount(), 1);

  deferreds[1].resolve({ text: 'друга фраза' });
  await idlePromise;

  assert.equal(queue.getPendingFinalCount(), 0);
  assert.deepEqual(finals.map((item) => item.text), ['перша фраза', 'друга фраза']);
});

test('runs interim previews only when enabled and idle, and drops stale interim replies after finalization', async () => {
  const interimCalls = [];
  const finalCalls = [];
  const interimDeferred = createDeferred();
  const finalDeferred = createDeferred();

  const queue = createLiveTranscriptionQueue({
    interimEnabled: true,
    runTask: (task) => (task.isInterim ? interimDeferred.promise : finalDeferred.promise),
    onInterimResult: (result) => interimCalls.push(result),
    onFinalResult: (result) => finalCalls.push(result),
  });

  // Starts interim when idle and enabled (WebGPU / L2).
  assert.equal(
    queue.requestInterim({ utteranceId: 1, startSeconds: 0, endSeconds: 1.5, audio: new Float32Array(4) }),
    true,
  );
  // Drops overlapping interim while worker is busy.
  assert.equal(
    queue.requestInterim({ utteranceId: 1, startSeconds: 0, endSeconds: 3, audio: new Float32Array(4) }),
    false,
  );

  // Utterance 1 finalizes before its interim completes.
  queue.enqueueFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 3.2, audio: new Float32Array(4) });
  interimDeferred.resolve({ text: 'застаріла чернетка' });
  await new Promise((r) => setTimeout(r, 0));

  // Stale interim must be ignored.
  assert.deepEqual(interimCalls, []);

  finalDeferred.resolve({ text: 'фінальна фраза' });
  await queue.waitUntilIdle();
  assert.deepEqual(finalCalls.map((item) => item.text), ['фінальна фраза']);

  // Switching to L1 (WASM) disables interim previews immediately.
  queue.setInterimEnabled(false);
  assert.equal(
    queue.requestInterim({ utteranceId: 2, startSeconds: 4, endSeconds: 5.5, audio: new Float32Array(4) }),
    false,
  );
});

test('ignores late results after cancel and reports final task errors without stalling queue', async () => {
  const errors = [];
  const finals = [];
  let attempt = 0;

  const queue = createLiveTranscriptionQueue({
    interimEnabled: true,
    runTask: async (task) => {
      attempt += 1;
      if (attempt === 1) throw new Error('temporary failure');
      return { text: `ok-${task.utteranceId}` };
    },
    onFinalResult: (result) => finals.push(result.text),
    onError: (error) => errors.push(error.message),
  });

  queue.enqueueFinal({ utteranceId: 1, startSeconds: 0, endSeconds: 2, audio: new Float32Array(2) });
  queue.enqueueFinal({ utteranceId: 2, startSeconds: 3, endSeconds: 5, audio: new Float32Array(2) });
  await queue.waitUntilIdle();

  assert.deepEqual(errors, ['temporary failure']);
  assert.deepEqual(finals, ['ok-2']);

  // Verify cancel discards pending late resolution.
  const late = createDeferred();
  const cancellableQueue = createLiveTranscriptionQueue({
    runTask: () => late.promise,
    onFinalResult: (result) => finals.push(result.text),
  });
  cancellableQueue.enqueueFinal({ utteranceId: 3, startSeconds: 6, endSeconds: 8, audio: new Float32Array(2) });
  cancellableQueue.cancel();
  late.resolve({ text: 'should-be-ignored' });
  await cancellableQueue.waitUntilIdle();
  assert.deepEqual(finals, ['ok-2']);
});
