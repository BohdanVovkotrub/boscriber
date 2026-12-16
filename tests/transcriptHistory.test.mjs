import assert from 'node:assert/strict';
import test from 'node:test';
import {
  addTranscriptHistoryItem,
  clearTranscriptHistory,
  deleteTranscriptHistoryItem,
  formatHistoryTimestamp,
  loadTranscriptHistory,
  MAX_TRANSCRIPT_HISTORY_ITEMS,
  updateTranscriptHistoryItem,
  upsertTranscriptHistoryItem,
} from '../src/features/transcription/transcriptHistory.js';

function createFakeStorage(maxBytes = Infinity) {
  const store = new Map();
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => {
      const str = String(v);
      if (str.length > maxBytes) {
        const err = new Error('QuotaExceededError');
        err.name = 'QuotaExceededError';
        throw err;
      }
      store.set(k, str);
    },
    removeItem: (k) => store.delete(k),
  };
}

test('adds transcript results newest-first, deletes individual items, and clears all history', () => {
  const storage = createFakeStorage();

  addTranscriptHistoryItem(
    { id: 'h1', sourceName: '1.m4a', modelId: 'whisper-small-multilingual', text: 'Перший запис', segments: [{ start: 0, end: 2, text: 'Перший запис' }], createdAt: 1000 },
    storage,
  );
  addTranscriptHistoryItem(
    { id: 'h2', sourceName: 'Наживо', modelId: 'whisper-large-v3-turbo', text: 'Другий запис', segments: [], createdAt: 2000 },
    storage,
  );

  const loaded = loadTranscriptHistory(storage);
  assert.deepEqual(loaded.map((i) => i.id), ['h2', 'h1']);
  assert.equal(loaded[0].sourceName, 'Наживо');
  assert.equal(loaded[1].segments.length, 1);

  const afterDelete = deleteTranscriptHistoryItem('h2', storage);
  assert.deepEqual(afterDelete.map((i) => i.id), ['h1']);

  const afterEdit = updateTranscriptHistoryItem(
    'h1',
    {
      text: 'Виправлений запис',
      segments: [{ start: 0, end: 2, text: 'Виправлений запис' }],
    },
    storage,
  );
  assert.equal(afterEdit[0].text, 'Виправлений запис');
  assert.equal(afterEdit[0].segments[0].text, 'Виправлений запис');

  const afterRename = updateTranscriptHistoryItem('h1', { sourceName: 'Інтерв’ю з експертом' }, storage);
  assert.equal(afterRename[0].sourceName, 'Інтерв’ю з експертом');
  assert.equal(afterRename[0].text, 'Виправлений запис');
  assert.equal(afterRename[0].segments.length, 1);

  const afterClear = clearTranscriptHistory(storage);
  assert.deepEqual(afterClear, []);
  assert.deepEqual(loadTranscriptHistory(storage), []);
});

test('enforces max history limit and trims oldest entries when storage quota is exceeded', () => {
  const storage = createFakeStorage();
  for (let i = 0; i < MAX_TRANSCRIPT_HISTORY_ITEMS + 5; i += 1) {
    addTranscriptHistoryItem({ id: `id-${i}`, text: `Запис ${i}`, createdAt: i * 1000 }, storage);
  }
  const capped = loadTranscriptHistory(storage);
  assert.equal(capped.length, MAX_TRANSCRIPT_HISTORY_ITEMS);
  assert.equal(capped[0].id, `id-${MAX_TRANSCRIPT_HISTORY_ITEMS + 4}`);

  // Tight quota storage forces trimming oldest entry while keeping the newest
  const tightStorage = createFakeStorage(190);
  addTranscriptHistoryItem({ id: 'old', text: 'Старий досить довгий текст для перевірки квоти', createdAt: 1000 }, tightStorage);
  const afterTrim = addTranscriptHistoryItem({ id: 'new', text: 'Новий текст', createdAt: 2000 }, tightStorage);
  assert.equal(afterTrim[0].id, 'new');
  assert.equal(afterTrim.length, 1);
});

test('formats history timestamps cleanly for today, yesterday, and older dates', () => {
  const now = new Date(2026, 11, 11, 18, 0);
  assert.equal(formatHistoryTimestamp(new Date(2026, 11, 11, 17, 5).getTime(), now), 'Сьогодні, 17:05');
  assert.equal(formatHistoryTimestamp(new Date(2026, 11, 10, 9, 30).getTime(), now), 'Вчора, 09:30');
  assert.equal(formatHistoryTimestamp(new Date(2026, 11, 2, 14, 15).getTime(), now), '2 гру, 14:15');
});

test('upserts incremental partial checkpoints into a single history item without duplicating entries', () => {
  const storage = createFakeStorage();

  // First partial segment creates a new entry
  const first = upsertTranscriptHistoryItem(
    {
      id: null,
      sourceName: 'long_interview1_audio.mp3',
      modelId: 'whisper-small-multilingual',
      text: 'Перша частина інтерв’ю',
      segments: [{ start: 0, end: 25, text: 'Перша частина інтерв’ю' }],
      createdAt: 1000,
    },
    storage,
  );
  assert.ok(first.id);
  assert.equal(first.items.length, 1);

  // Second partial updates the SAME item in place (no duplicate)
  const second = upsertTranscriptHistoryItem(
    {
      id: first.id,
      sourceName: 'long_interview1_audio.mp3',
      modelId: 'whisper-small-multilingual',
      text: 'Перша частина інтерв’ю\nДруга частина інтерв’ю',
      segments: [
        { start: 0, end: 25, text: 'Перша частина інтерв’ю' },
        { start: 26, end: 52, text: 'Друга частина інтерв’ю' },
      ],
      createdAt: 2000,
    },
    storage,
  );
  assert.equal(second.id, first.id);
  assert.equal(second.items.length, 1);
  assert.equal(second.items[0].segments.length, 2);
  assert.match(second.items[0].text, /Друга частина/);

  // Reloading from storage after simulated iOS Safari tab crash preserves the 60% checkpoint
  const recovered = loadTranscriptHistory(storage);
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].id, first.id);
  assert.equal(recovered[0].segments.length, 2);
});
