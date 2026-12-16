export const FLIGHT_RECORDER_STORAGE_KEY = 'whisper-web:flight-recorder';
export const MAX_FLIGHT_LOG_ENTRIES = 160;

const BLOCKED_KEYS = new Set([
  'text',
  'transcript',
  'audio',
  'samples',
  'pcm',
  'tokens',
  'tokenIds',
  'buffer',
]);

function sanitizeScalarData(data) {
  if (!data || typeof data !== 'object') return undefined;
  const out = {};
  let count = 0;
  for (const [key, value] of Object.entries(data)) {
    if (BLOCKED_KEYS.has(key)) continue;
    if (value === null || typeof value === 'boolean') {
      out[key] = value;
      count += 1;
    } else if (typeof value === 'number' && Number.isFinite(value)) {
      out[key] = Math.round(value * 1000) / 1000;
      count += 1;
    } else if (typeof value === 'string') {
      out[key] = value.length > 180 ? `${value.slice(0, 177)}...` : value;
      count += 1;
    } else if (Array.isArray(value) && value.length <= 8 && value.every((v) => typeof v === 'number' || typeof v === 'string')) {
      out[key] = value.join('x');
      count += 1;
    }
  }
  return count > 0 ? out : undefined;
}

function createEmptyState(now = Date.now()) {
  return {
    version: 1,
    sessionId: `s-${now.toString(36)}`,
    sessionStartedAt: now,
    inFlight: null,
    interruptedPrevious: null,
    entries: [],
  };
}

function readState(storage = globalThis.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') {
    return createEmptyState();
  }
  try {
    const raw = storage.getItem(FLIGHT_RECORDER_STORAGE_KEY);
    if (!raw) return createEmptyState();
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.entries)) {
      return createEmptyState();
    }
    return {
      version: 1,
      sessionId: typeof parsed.sessionId === 'string' ? parsed.sessionId : `s-${Date.now().toString(36)}`,
      sessionStartedAt: Number.isFinite(parsed.sessionStartedAt) ? Number(parsed.sessionStartedAt) : Date.now(),
      inFlight: parsed.inFlight && typeof parsed.inFlight === 'object' ? parsed.inFlight : null,
      interruptedPrevious:
        parsed.interruptedPrevious && typeof parsed.interruptedPrevious === 'object'
          ? parsed.interruptedPrevious
          : null,
      entries: parsed.entries.slice(-MAX_FLIGHT_LOG_ENTRIES),
    };
  } catch {
    return createEmptyState();
  }
}

function writeState(state, storage = globalThis.localStorage) {
  if (!storage || typeof storage.setItem !== 'function') return false;
  try {
    const trimmed = {
      ...state,
      entries: state.entries.slice(-MAX_FLIGHT_LOG_ENTRIES),
    };
    storage.setItem(FLIGHT_RECORDER_STORAGE_KEY, JSON.stringify(trimmed));
    return true;
  } catch {
    // If quota is tight, drop half of older entries and retry once.
    try {
      const reduced = {
        ...state,
        entries: state.entries.slice(-Math.floor(MAX_FLIGHT_LOG_ENTRIES / 2)),
      };
      storage.setItem(FLIGHT_RECORDER_STORAGE_KEY, JSON.stringify(reduced));
      return true;
    } catch {
      return false;
    }
  }
}

function appendEntry(state, event, data, now = Date.now()) {
  const safeData = sanitizeScalarData(data);
  const entry = {
    ts: now,
    relMs: Math.max(0, now - state.sessionStartedAt),
    event: String(event || 'event'),
    ...(safeData ? { data: safeData } : {}),
  };
  state.entries.push(entry);
  if (state.entries.length > MAX_FLIGHT_LOG_ENTRIES) {
    state.entries = state.entries.slice(-MAX_FLIGHT_LOG_ENTRIES);
  }
  if (state.inFlight) {
    state.inFlight.lastEvent = entry.event;
    state.inFlight.lastEventAt = now;
  }
  return entry;
}

/**
 * Initializes a new browser boot session. If the previous session had an active
 * `inFlight` operation (e.g. killed abruptly by iOS Safari Jetsam), records a
 * prominent crash-detected marker immediately after the last persisted checkpoint.
 */
export function initFlightRecorderSession(
  meta = {},
  storage = globalThis.localStorage,
  now = Date.now(),
) {
  const state = readState(storage);
  let crashDetected = false;

  if (state.inFlight) {
    crashDetected = true;
    const prev = state.inFlight;
    state.interruptedPrevious = {
      operation: String(prev.operation ?? 'unknown'),
      modelId: String(prev.modelId ?? ''),
      startedAt: Number.isFinite(prev.startedAt) ? Number(prev.startedAt) : now,
      lastEvent: String(prev.lastEvent ?? 'unknown'),
      lastEventAt: Number.isFinite(prev.lastEventAt) ? Number(prev.lastEventAt) : now,
      detectedAt: now,
    };
    state.inFlight = null;
    appendEntry(
      state,
      'CRASH_DETECTED',
      {
        operation: state.interruptedPrevious.operation,
        modelId: state.interruptedPrevious.modelId,
        lastEvent: state.interruptedPrevious.lastEvent,
        elapsedBeforeCrashMs: Math.max(
          0,
          state.interruptedPrevious.lastEventAt - state.interruptedPrevious.startedAt,
        ),
      },
      now,
    );
  }

  state.sessionId = `s-${now.toString(36)}`;
  state.sessionStartedAt = now;
  appendEntry(state, 'app:boot', meta, now);
  writeState(state, storage);

  return {
    crashDetected,
    interruptedPrevious: state.interruptedPrevious,
    entriesCount: state.entries.length,
  };
}

/** Synchronously records a single technical checkpoint to localStorage. */
export function recordFlightEvent(
  event,
  data = undefined,
  storage = globalThis.localStorage,
  now = Date.now(),
) {
  const state = readState(storage);
  appendEntry(state, event, data, now);
  writeState(state, storage);
}

/** Synchronously marks a heavy operation as in-flight so Jetsam tab kills are detected on reload. */
export function markFlightOperationStart(
  operation,
  data = {},
  storage = globalThis.localStorage,
  now = Date.now(),
) {
  const state = readState(storage);
  state.inFlight = {
    operation: String(operation || 'job'),
    modelId: typeof data?.modelId === 'string' ? data.modelId : '',
    startedAt: now,
    lastEvent: `${operation}:start`,
    lastEventAt: now,
  };
  appendEntry(state, `${operation}:start`, data, now);
  writeState(state, storage);
}

/** Synchronously clears the active in-flight marker on normal completion, stop, or handled error. */
export function markFlightOperationEnd(
  operation,
  status = 'done',
  data = undefined,
  storage = globalThis.localStorage,
  now = Date.now(),
) {
  const state = readState(storage);
  const elapsedMs = state.inFlight?.startedAt ? Math.max(0, now - state.inFlight.startedAt) : undefined;
  state.inFlight = null;
  appendEntry(
    state,
    `${operation}:${status}`,
    elapsedMs !== undefined ? { ...(data ?? {}), totalMs: elapsedMs } : data,
    now,
  );
  writeState(state, storage);
}

export function readFlightRecorderSnapshot(storage = globalThis.localStorage) {
  const state = readState(storage);
  return {
    sessionId: state.sessionId,
    entries: state.entries,
    inFlight: state.inFlight,
    interruptedPrevious: state.interruptedPrevious,
    hasCrash: Boolean(state.interruptedPrevious),
  };
}

export function clearFlightRecorder(storage = globalThis.localStorage) {
  if (!storage || typeof storage.removeItem !== 'function') return;
  try {
    storage.removeItem(FLIGHT_RECORDER_STORAGE_KEY);
  } catch {
    // Ignore restricted storage errors.
  }
}

function formatClockIso(ts) {
  try {
    return new Date(ts).toISOString().replace('T', ' ').slice(0, 23);
  } catch {
    return String(ts);
  }
}

/** Formats the persisted flight recorder entries into a clean plain-text log report. */
export function formatFlightLogText(snapshot = readFlightRecorderSnapshot()) {
  const lines = [];
  if (snapshot.interruptedPrevious) {
    const prev = snapshot.interruptedPrevious;
    lines.push(
      `[!] ВИЯВЛЕНО АВАРІЙНЕ ЗАВЕРШЕННЯ ПОПЕРЕДНЬОЇ СЕСІЇ (ймовірно iOS Jetsam / OOM)`,
    );
    lines.push(
      `    Операція: ${prev.operation} | Модель: ${prev.modelId || '—'} | Останній крок: ${prev.lastEvent}`,
    );
    lines.push('');
  }

  if (!snapshot.entries || snapshot.entries.length === 0) {
    lines.push('Журнал порожній.');
    return lines.join('\n');
  }

  for (const entry of snapshot.entries) {
    const stamp = formatClockIso(entry.ts);
    const rel = `+${(entry.relMs / 1000).toFixed(2)}s`;
    const details = entry.data
      ? ' ' +
        Object.entries(entry.data)
          .map(([k, v]) => `${k}=${v}`)
          .join(' ')
      : '';
    const prefix = entry.event === 'CRASH_DETECTED' ? '>>> ' : '';
    lines.push(`${prefix}${stamp} (${rel}) ${entry.event}${details}`);
  }
  return lines.join('\n');
}
