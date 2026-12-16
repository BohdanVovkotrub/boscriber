import test from 'node:test';
import assert from 'node:assert/strict';
import {
  completeWorkerSelfDispose,
  disposeWorkerGracefully,
} from '../src/features/transcription/workerLifecycle.js';

function createMockWorker({ onDisposeMessage } = {}) {
  const listeners = new Map();
  let terminated = false;
  const posted = [];

  const emit = (type, payload) => {
    const set = listeners.get(type);
    if (!set) return;
    for (const fn of [...set]) {
      fn(payload);
    }
  };

  return {
    posted,
    get terminated() {
      return terminated;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    postMessage(msg) {
      posted.push(msg);
      if (onDisposeMessage) {
        onDisposeMessage(msg, emit);
      }
    },
    terminate() {
      terminated = true;
    },
    emit,
  };
}

test('disposeWorkerGracefully completes immediately upon disposed handshake without terminate()', async () => {
  const startedAt = performance.now();
  const worker = createMockWorker({
    onDisposeMessage(msg, emit) {
      assert.deepEqual(msg, { type: 'dispose' });
      queueMicrotask(() => emit('message', { data: { type: 'disposed' } }));
    },
  });

  const result = await disposeWorkerGracefully(worker, { timeoutMs: 2000 });
  const elapsedMs = performance.now() - startedAt;

  assert.deepEqual(result, { graceful: true, forcedTerminate: false, timedOut: false });
  assert.equal(worker.terminated, false);
  // Proves there is no hardcoded 250ms sleep.
  assert.ok(elapsedMs < 150, `Expected immediate handshake (<150ms), took ${elapsedMs.toFixed(1)}ms`);
});

test('disposeWorkerGracefully falls back to emergency terminate() after timeout', async () => {
  const worker = createMockWorker();
  const result = await disposeWorkerGracefully(worker, { timeoutMs: 30 });

  assert.deepEqual(result, { graceful: false, forcedTerminate: true, timedOut: true });
  assert.equal(worker.terminated, true);
});

test('disposeWorkerGracefully terminates on worker error event or postMessage throw', async () => {
  const errorWorker = createMockWorker({
    onDisposeMessage(_msg, emit) {
      queueMicrotask(() => emit('error', new Error('crash')));
    },
  });
  const errResult = await disposeWorkerGracefully(errorWorker, { timeoutMs: 500 });
  assert.deepEqual(errResult, { graceful: false, forcedTerminate: true, timedOut: false });
  assert.equal(errorWorker.terminated, true);

  const throwingWorker = createMockWorker({
    onDisposeMessage() {
      throw new Error('detached');
    },
  });
  const throwResult = await disposeWorkerGracefully(throwingWorker, { timeoutMs: 500 });
  assert.deepEqual(throwResult, { graceful: false, forcedTerminate: true, timedOut: false });
  assert.equal(throwingWorker.terminated, true);
});

test('disposeWorkerGracefully handles null worker safely', async () => {
  const result = await disposeWorkerGracefully(null);
  assert.deepEqual(result, { graceful: true, forcedTerminate: false, timedOut: false });
});

test('completeWorkerSelfDispose runs release -> postMessage(disposed) -> closeWorker in strict order', async () => {
  const events = [];
  await completeWorkerSelfDispose({
    release: async () => {
      events.push('release-start');
      await new Promise((r) => setTimeout(r, 5));
      events.push('release-done');
    },
    postMessage: (msg) => {
      events.push(`post:${msg.type}`);
    },
    closeWorker: () => {
      events.push('close');
    },
  });

  assert.deepEqual(events, ['release-start', 'release-done', 'post:disposed', 'close']);
});

test('completeWorkerSelfDispose still notifies disposed and closes even if release throws', async () => {
  const events = [];
  await assert.rejects(
    completeWorkerSelfDispose({
      release: async () => {
        events.push('release-fail');
        throw new Error('release error');
      },
      postMessage: (msg) => {
        events.push(`post:${msg.type}`);
      },
      closeWorker: () => {
        events.push('close');
      },
    }),
    /release error/,
  );

  assert.deepEqual(events, ['release-fail', 'post:disposed', 'close']);
});
