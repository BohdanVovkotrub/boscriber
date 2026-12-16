import assert from 'node:assert/strict';
import test from 'node:test';
import { createScreenWakeLockController } from '../src/features/device/screenWakeLock.js';

function createMockDoc(initialState = 'visible') {
  const listeners = new Map();
  return {
    visibilityState: initialState,
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, new Set());
      listeners.get(type).add(fn);
    },
    removeEventListener(type, fn) {
      listeners.get(type)?.delete(fn);
    },
    emit(type) {
      for (const fn of listeners.get(type) ?? []) fn();
    },
    listenerCount(type) {
      return listeners.get(type)?.size ?? 0;
    },
  };
}

function createMockWakeLock() {
  let requestCount = 0;
  let releaseCount = 0;
  let activeReleaseCb = null;

  return {
    get requestCount() {
      return requestCount;
    },
    get releaseCount() {
      return releaseCount;
    },
    simulateSystemRelease() {
      const cb = activeReleaseCb;
      activeReleaseCb = null;
      cb?.();
    },
    nav: {
      wakeLock: {
        async request(type) {
          assert.equal(type, 'screen');
          requestCount += 1;
          let released = false;
          return {
            get released() {
              return released;
            },
            addEventListener(event, cb) {
              if (event === 'release') activeReleaseCb = cb;
            },
            async release() {
              if (!released) {
                released = true;
                releaseCount += 1;
              }
            },
          };
        },
      },
    },
  };
}

test('acquires screen wake lock, re-acquires after visibility return, and releases cleanly', async () => {
  const doc = createMockDoc('visible');
  const mock = createMockWakeLock();
  const controller = createScreenWakeLockController({ nav: mock.nav, doc });

  assert.equal(await controller.acquire(), true);
  assert.equal(controller.isActive(), true);
  assert.equal(mock.requestCount, 1);
  assert.equal(doc.listenerCount('visibilitychange'), 1);

  // Simulate iOS releasing wake lock when tab hides, then returning to foreground
  doc.visibilityState = 'hidden';
  mock.simulateSystemRelease();
  assert.equal(controller.isActive(), false);

  doc.visibilityState = 'visible';
  doc.emit('visibilitychange');
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(mock.requestCount, 2);
  assert.equal(controller.isActive(), true);

  // Release detaches visibility listener and drops sentinel
  await controller.release();
  assert.equal(controller.isActive(), false);
  assert.equal(mock.releaseCount, 1);
  assert.equal(doc.listenerCount('visibilitychange'), 0);
});

test('handles unsupported wakeLock API or rejected requests silently without throwing', async () => {
  const doc = createMockDoc('visible');
  const unsupported = createScreenWakeLockController({ nav: {}, doc });
  assert.equal(await unsupported.acquire(), false);
  assert.equal(unsupported.isActive(), false);
  await unsupported.release();

  const rejecting = createScreenWakeLockController({
    nav: {
      wakeLock: {
        async request() {
          throw new Error('NotAllowedError');
        },
      },
    },
    doc,
  });
  assert.equal(await rejecting.acquire(), false);
  assert.equal(rejecting.isActive(), false);
  await rejecting.release();
});
