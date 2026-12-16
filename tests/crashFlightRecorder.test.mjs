import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clearFlightRecorder,
  FLIGHT_RECORDER_STORAGE_KEY,
  formatFlightLogText,
  initFlightRecorderSession,
  markFlightOperationEnd,
  markFlightOperationStart,
  MAX_FLIGHT_LOG_ENTRIES,
  readFlightRecorderSnapshot,
  recordFlightEvent,
} from '../src/features/diagnostics/crashFlightRecorder.js';

function createMemoryStorage() {
  const map = new Map();
  return {
    getItem(key) {
      return map.has(key) ? map.get(key) : null;
    },
    setItem(key, value) {
      map.set(key, String(value));
    },
    removeItem(key) {
      map.delete(key);
    },
  };
}

test('detects interrupted in-flight session on next boot and preserves last checkpoint', () => {
  const storage = createMemoryStorage();

  const boot1 = initFlightRecorderSession({ platform: 'ios' }, storage, 1_000);
  assert.equal(boot1.crashDetected, false);

  markFlightOperationStart('file', { modelId: 'whisper-medium-multilingual', platform: 'ios' }, storage, 2_000);
  recordFlightEvent('encoder:bytes-loaded', { mb: 298.6, ms: 410 }, storage, 2_500);
  recordFlightEvent('encoder:session-creating', { mb: 298.6 }, storage, 2_600);
  // Simulated iOS Jetsam tab kill here (no markFlightOperationEnd called!)

  const boot2 = initFlightRecorderSession({ platform: 'ios' }, storage, 5_000);
  assert.equal(boot2.crashDetected, true);
  assert.equal(boot2.interruptedPrevious?.operation, 'file');
  assert.equal(boot2.interruptedPrevious?.modelId, 'whisper-medium-multilingual');
  assert.equal(boot2.interruptedPrevious?.lastEvent, 'encoder:session-creating');

  const snapshot = readFlightRecorderSnapshot(storage);
  assert.equal(snapshot.hasCrash, true);
  assert.equal(snapshot.inFlight, null);
  const formatted = formatFlightLogText(snapshot);
  assert.match(formatted, /ВИЯВЛЕНО АВАРІЙНЕ ЗАВЕРШЕННЯ/);
  assert.match(formatted, /encoder:session-creating/);
  assert.match(formatted, /CRASH_DETECTED/);
});

test('does not report a crash after normal completion and strips private payload fields', () => {
  const storage = createMemoryStorage();

  initFlightRecorderSession({ platform: 'ios' }, storage, 10_000);
  markFlightOperationStart('file', { modelId: 'whisper-small-multilingual' }, storage, 11_000);
  recordFlightEvent(
    'decoder:seg-done',
    {
      chars: 42,
      text: 'приватний текст транскрипту',
      transcript: 'секрет',
      audio: new Float32Array([1, 2, 3]),
      samples: [0.1, 0.2],
      dims: [1, 1500, 1024],
    },
    storage,
    12_000,
  );
  markFlightOperationEnd('file', 'done', { segments: 3 }, storage, 13_000);

  const boot2 = initFlightRecorderSession({ platform: 'ios' }, storage, 20_000);
  assert.equal(boot2.crashDetected, false);

  const rawStored = storage.getItem(FLIGHT_RECORDER_STORAGE_KEY);
  assert.doesNotMatch(rawStored, /приватний текст|секрет/);
  assert.match(rawStored, /1x1500x1024/);
});

test('enforces ring buffer entry limit and clears storage cleanly', () => {
  const storage = createMemoryStorage();
  initFlightRecorderSession({ platform: 'desktop' }, storage, 1000);

  for (let i = 0; i < MAX_FLIGHT_LOG_ENTRIES + 40; i += 1) {
    recordFlightEvent(`step:${i}`, { i }, storage, 2000 + i);
  }

  const snap = readFlightRecorderSnapshot(storage);
  assert.equal(snap.entries.length, MAX_FLIGHT_LOG_ENTRIES);
  assert.equal(snap.entries.at(-1)?.event, `step:${MAX_FLIGHT_LOG_ENTRIES + 39}`);

  clearFlightRecorder(storage);
  assert.equal(readFlightRecorderSnapshot(storage).entries.length, 0);
  assert.match(formatFlightLogText(readFlightRecorderSnapshot(storage)), /Журнал порожній/);
});
