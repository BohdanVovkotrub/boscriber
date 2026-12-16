export const TRANSCRIPT_HISTORY_STORAGE_KEY = 'whisper-web:transcript-history';
export const MAX_TRANSCRIPT_HISTORY_ITEMS = 25;

const UK_MONTHS_SHORT = ['січ', 'лют', 'бер', 'кві', 'тра', 'чер', 'лип', 'сер', 'вер', 'жов', 'лис', 'гру'];

function pad2(n) {
  return String(Math.floor(Math.max(0, n))).padStart(2, '0');
}

function sanitizeSegments(segments) {
  if (!Array.isArray(segments)) return [];
  const cleaned = [];
  for (const seg of segments) {
    const text = String(seg?.text ?? '').trim();
    if (!text) continue;
    cleaned.push({
      start: Number.isFinite(seg?.start) ? Number(seg.start) : 0,
      end: Number.isFinite(seg?.end) ? Number(seg.end) : 0,
      text,
      ...(typeof seg?.language === 'string' && seg.language.trim() ? { language: seg.language.trim() } : {}),
    });
  }
  return cleaned;
}

function isValidItem(item) {
  return Boolean(
    item &&
      typeof item === 'object' &&
      typeof item.id === 'string' &&
      item.id.length > 0 &&
      typeof item.text === 'string' &&
      item.text.trim().length > 0,
  );
}

/** Reads saved transcript history items (newest first) from localStorage. */
export function loadTranscriptHistory(storage = globalThis.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') return [];
  try {
    const raw = storage.getItem(TRANSCRIPT_HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(isValidItem)
      .slice(0, MAX_TRANSCRIPT_HISTORY_ITEMS)
      .map((item) => ({
        id: item.id,
        createdAt: Number.isFinite(item.createdAt) ? Number(item.createdAt) : Date.now(),
        sourceName: typeof item.sourceName === 'string' && item.sourceName.trim() ? item.sourceName.trim() : 'Запис',
        modelId: typeof item.modelId === 'string' ? item.modelId : '',
        text: item.text.trim(),
        segments: sanitizeSegments(item.segments),
      }));
  } catch {
    return [];
  }
}

/** Saves history array to localStorage, trimming oldest items if quota is exceeded. */
export function saveTranscriptHistory(items, storage = globalThis.localStorage) {
  if (!storage || typeof storage.setItem !== 'function') return items;
  let candidate = Array.isArray(items) ? items.slice(0, MAX_TRANSCRIPT_HISTORY_ITEMS) : [];

  while (candidate.length > 0) {
    try {
      storage.setItem(TRANSCRIPT_HISTORY_STORAGE_KEY, JSON.stringify(candidate));
      return candidate;
    } catch {
      // QuotaExceededError or similar: drop the oldest item and retry.
      candidate = candidate.slice(0, -1);
    }
  }

  try {
    storage.removeItem?.(TRANSCRIPT_HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage removal errors.
  }
  return [];
}

/** Adds a new transcript result to the top of history and persists it. */
export function addTranscriptHistoryItem(
  { sourceName, modelId, text, segments = [], createdAt = Date.now(), id } = {},
  storage = globalThis.localStorage,
) {
  const cleanText = String(text ?? '').trim();
  const existing = loadTranscriptHistory(storage);
  if (!cleanText) return existing;

  const item = {
    id: id || `${createdAt}-${Math.random().toString(36).slice(2, 8)}`,
    createdAt: Number.isFinite(createdAt) ? Number(createdAt) : Date.now(),
    sourceName: typeof sourceName === 'string' && sourceName.trim() ? sourceName.trim() : 'Запис із мікрофона',
    modelId: typeof modelId === 'string' ? modelId : '',
    text: cleanText,
    segments: sanitizeSegments(segments),
  };

  const next = [item, ...existing].slice(0, MAX_TRANSCRIPT_HISTORY_ITEMS);
  return saveTranscriptHistory(next, storage);
}

/** Updates an existing history item's title, text, or segments after user editing and persists it. */
export function updateTranscriptHistoryItem(
  id,
  { sourceName, text, segments } = {},
  storage = globalThis.localStorage,
) {
  const existing = loadTranscriptHistory(storage);
  if (!id) return existing;

  const nextSourceName = typeof sourceName === 'string' ? sourceName.trim() : undefined;
  const nextText = typeof text === 'string' ? text.trim() : undefined;
  if (!nextSourceName && !nextText && !Array.isArray(segments)) return existing;

  let changed = false;
  const next = existing.map((item) => {
    if (item.id !== id) return item;
    changed = true;
    return {
      ...item,
      ...(nextSourceName ? { sourceName: nextSourceName } : {}),
      ...(nextText ? { text: nextText } : {}),
      ...(Array.isArray(segments) ? { segments: sanitizeSegments(segments) } : {}),
    };
  });

  return changed ? saveTranscriptHistory(next, storage) : existing;
}

/**
 * Creates or updates a single history checkpoint by ID without duplicating entries,
 * so partial results from long files survive OOM errors or mobile tab reloads.
 */
export function upsertTranscriptHistoryItem(
  { id = null, sourceName, modelId, text, segments = [], createdAt = Date.now() } = {},
  storage = globalThis.localStorage,
) {
  const cleanText = String(text ?? '').trim();
  const existing = loadTranscriptHistory(storage);
  if (!cleanText) {
    return { id: id || null, items: existing };
  }

  if (id && existing.some((item) => item.id === id)) {
    const items = updateTranscriptHistoryItem(id, { sourceName, text: cleanText, segments }, storage);
    return { id, items };
  }

  const nextId = id || `${createdAt}-${Math.random().toString(36).slice(2, 8)}`;
  const items = addTranscriptHistoryItem(
    { id: nextId, sourceName, modelId, text: cleanText, segments, createdAt },
    storage,
  );
  return { id: nextId, items };
}

/** Deletes a single history item by ID and returns the updated list. */
export function deleteTranscriptHistoryItem(id, storage = globalThis.localStorage) {
  const existing = loadTranscriptHistory(storage);
  const next = existing.filter((item) => item.id !== id);
  if (next.length === 0) {
    clearTranscriptHistory(storage);
    return [];
  }
  return saveTranscriptHistory(next, storage);
}

/** Removes all saved transcript history items from localStorage. */
export function clearTranscriptHistory(storage = globalThis.localStorage) {
  if (!storage || typeof storage.removeItem !== 'function') return [];
  try {
    storage.removeItem(TRANSCRIPT_HISTORY_STORAGE_KEY);
  } catch {
    // Ignore storage errors.
  }
  return [];
}

/** Formats a history timestamp concisely in Ukrainian ("Сьогодні, 17:52" / "Вчора, 14:10" / "11 гру, 17:52"). */
export function formatHistoryTimestamp(timestamp, now = new Date()) {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) return '';
  const timePart = `${pad2(date.getHours())}:${pad2(date.getMinutes())}`;

  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfDate = new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
  const diffDays = Math.round((startOfToday - startOfDate) / (24 * 60 * 60 * 1000));

  if (diffDays === 0) return `Сьогодні, ${timePart}`;
  if (diffDays === 1) return `Вчора, ${timePart}`;
  return `${date.getDate()} ${UK_MONTHS_SHORT[date.getMonth()]}, ${timePart}`;
}
