export const DEFAULT_VIDEO_WINDOW_SECONDS = 60;
export const MOBILE_VIDEO_WINDOW_SECONDS = 30;
export const MOBILE_ASR_WORKER_RECYCLE_WINDOWS = 10;
export const WINDOWED_AUDIO_MIN_DURATION_SECONDS = 90;
export const WINDOWED_AUDIO_MIN_FILE_BYTES = 5 * 1024 * 1024;

/**
 * Selects a RAM-safe streaming window length: 30s on mobile/iOS browsers to cut peak
 * decode + VAD buffers in half and surface the first transcript sooner; 60s on desktop.
 */
export function resolveStreamingWindowSeconds(platform = 'desktop') {
  return platform === 'ios' || platform === 'android'
    ? MOBILE_VIDEO_WINDOW_SECONDS
    : DEFAULT_VIDEO_WINDOW_SECONDS;
}

/**
 * Determines when to recycle the long-lived ASR Worker on mobile/iOS between windows
 * so fragmented ONNX WASM linear memory is reclaimed before it hits Safari's ceiling.
 */
export function shouldRecycleAsrWorker({ platform = 'desktop', windowsProcessed = 0 } = {}) {
  const isMobile = platform === 'ios' || platform === 'android';
  if (!isMobile) return false;
  return (
    Number.isInteger(windowsProcessed) &&
    windowsProcessed > 0 &&
    windowsProcessed % MOBILE_ASR_WORKER_RECYCLE_WINDOWS === 0
  );
}

/**
 * Maps per-window progress into a strictly monotonic global percentage (1..99)
 * across the entire file, never resetting to null or rolling backward between windows.
 */
export function computeWindowedGlobalProgress({
  windowStart = 0,
  windowEnd = 0,
  totalDuration = 0,
  localPercent = null,
  previousProgress = null,
} = {}) {
  const prev =
    typeof previousProgress === 'number' && Number.isFinite(previousProgress)
      ? Math.min(99, Math.max(1, previousProgress))
      : null;

  if (!Number.isFinite(totalDuration) || totalDuration <= 0) {
    return prev;
  }

  const safeStart = Math.max(0, Number.isFinite(windowStart) ? windowStart : 0);
  const safeEnd = Math.max(safeStart, Number.isFinite(windowEnd) ? windowEnd : safeStart);
  const windowSpan = safeEnd - safeStart;
  const hasLocal = typeof localPercent === 'number' && Number.isFinite(localPercent);
  const clampedLocal = hasLocal ? Math.min(100, Math.max(0, localPercent)) : 0;

  const rawPercent = ((safeStart + (clampedLocal / 100) * windowSpan) / totalDuration) * 100;
  const monotonic = prev !== null ? Math.max(prev, rawPercent) : rawPercent;
  return Math.min(99, Math.max(1, monotonic));
}

/**
 * Computes a conservative ("with safety buffer") remaining time estimate in seconds
 * from real completed audio duration and elapsed transcription wall time.
 * Intentionally overestimates by 15%–28% so users are pleasantly surprised instead of misled.
 */
export function estimateConservativeRemainingSeconds({
  completedAudioSeconds = 0,
  totalAudioSeconds = 0,
  elapsedSeconds = 0,
} = {}) {
  if (
    !Number.isFinite(completedAudioSeconds) ||
    !Number.isFinite(totalAudioSeconds) ||
    !Number.isFinite(elapsedSeconds) ||
    completedAudioSeconds < 20 ||
    totalAudioSeconds <= completedAudioSeconds ||
    elapsedSeconds < 4
  ) {
    return null;
  }

  const remainingAudio = totalAudioSeconds - completedAudioSeconds;
  const progressRatio = Math.min(1, Math.max(0, completedAudioSeconds / totalAudioSeconds));
  const rawRemaining = elapsedSeconds * (remainingAudio / completedAudioSeconds);
  // Taper safety margin from +28% early on to +15% near completion
  const bufferFactor = 1.28 - 0.13 * Math.min(1, Math.max(0, (progressRatio - 0.15) / 0.7));
  return Math.max(1, Math.ceil(rawRemaining * bufferFactor));
}

/**
 * Computes a sleep-proof conservative remaining time estimate from a rolling window
 * of completed active windows, ignoring any window interrupted by screen lock / tab backgrounding.
 */
export function estimateActiveWindowRemainingSeconds({
  samples = [],
  completedAudioSeconds = 0,
  totalAudioSeconds = 0,
  maxSamples = 8,
} = {}) {
  if (
    !Array.isArray(samples) ||
    !Number.isFinite(completedAudioSeconds) ||
    !Number.isFinite(totalAudioSeconds) ||
    totalAudioSeconds <= completedAudioSeconds
  ) {
    return null;
  }

  const clean = samples.filter(
    (entry) =>
      entry &&
      !entry.interruptedByHidden &&
      Number.isFinite(entry.audioSeconds) &&
      entry.audioSeconds > 0 &&
      Number.isFinite(entry.wallSeconds) &&
      entry.wallSeconds > 0,
  );
  if (clean.length === 0) return null;

  const recent = clean.slice(-Math.max(1, Math.floor(maxSamples)));
  let recentAudio = 0;
  let recentWall = 0;
  for (const entry of recent) {
    recentAudio += entry.audioSeconds;
    recentWall += entry.wallSeconds;
  }
  if (recentAudio < 20 || recentWall < 4) return null;

  const remainingAudio = totalAudioSeconds - completedAudioSeconds;
  const progressRatio = Math.min(1, Math.max(0, completedAudioSeconds / totalAudioSeconds));
  const rawRemaining = remainingAudio * (recentWall / recentAudio);
  const bufferFactor = 1.28 - 0.13 * Math.min(1, Math.max(0, (progressRatio - 0.15) / 0.7));
  return Math.max(1, Math.ceil(rawRemaining * bufferFactor));
}

/**
 * Decides whether an audio file should be decoded window-by-window (60s streaming)
 * instead of decoding the entire file into RAM at once.
 */
export function shouldUseWindowedAudioDecoding({
  durationSeconds = 0,
  fileSizeBytes = 0,
} = {}) {
  const safeDur = Number.isFinite(durationSeconds) && durationSeconds > 0 ? durationSeconds : 0;
  const safeBytes = Number.isFinite(fileSizeBytes) && fileSizeBytes > 0 ? fileSizeBytes : 0;
  return safeDur > WINDOWED_AUDIO_MIN_DURATION_SECONDS || safeBytes > WINDOWED_AUDIO_MIN_FILE_BYTES;
}

/**
 * Concatenates multiple encoded audio packet byte slices into one tightly-sized Uint8Array.
 */
export function concatByteChunks(chunks = []) {
  if (!Array.isArray(chunks) || chunks.length === 0) {
    return new Uint8Array(0);
  }
  let totalLength = 0;
  for (const chunk of chunks) {
    if (chunk && typeof chunk.byteLength === 'number') {
      totalLength += chunk.byteLength;
    }
  }
  const merged = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    if (!chunk || !chunk.byteLength) continue;
    const view =
      chunk instanceof Uint8Array
        ? chunk
        : new Uint8Array(chunk.buffer, chunk.byteOffset ?? 0, chunk.byteLength);
    merged.set(view, offset);
    offset += view.byteLength;
  }
  return merged;
}

/**
 * Plans the next time window `[startSeconds, endSeconds]` for streaming video extraction.
 * Absorbs tiny trailing tails (<= 8s) into the current window to avoid wasteful micro-windows.
 */
export function planNextWindowRange({
  cursorSeconds = 0,
  totalDurationSeconds = 0,
  windowSeconds = DEFAULT_VIDEO_WINDOW_SECONDS,
  minTailSeconds = 8,
} = {}) {
  const safeTotal = Number.isFinite(totalDurationSeconds) && totalDurationSeconds > 0 ? totalDurationSeconds : 0;
  const safeWindow = Number.isFinite(windowSeconds) && windowSeconds > 1 ? windowSeconds : DEFAULT_VIDEO_WINDOW_SECONDS;
  const startSeconds = Math.max(0, Number.isFinite(cursorSeconds) ? cursorSeconds : 0);

  if (safeTotal <= 0 || startSeconds >= safeTotal) {
    return { startSeconds: safeTotal, endSeconds: safeTotal, isFinalWindow: true };
  }

  const remaining = safeTotal - startSeconds;
  if (remaining <= safeWindow + minTailSeconds) {
    return { startSeconds, endSeconds: safeTotal, isFinalWindow: true };
  }

  return {
    startSeconds,
    endSeconds: startSeconds + safeWindow,
    isFinalWindow: false,
  };
}

/**
 * Prevents cutting words in half at the end of a streaming audio window:
 * if the last VAD speech segment touches the right boundary of a non-final window
 * (and starts clearly after 0s so forward progress is guaranteed), defers that segment
 * and returns its start offset so the next window begins right where that utterance started.
 */
export function splitTrailingBoundarySegments(
  segments,
  {
    windowDurationSeconds = 0,
    isFinalWindow = true,
    boundaryMarginSeconds = 0.6,
    minAdvanceSeconds = 1.0,
  } = {},
) {
  if (!Array.isArray(segments) || segments.length === 0 || isFinalWindow || windowDurationSeconds <= 0) {
    return {
      segmentsToTranscribe: Array.isArray(segments) ? segments : [],
      carryOverOffsetSeconds: null,
    };
  }

  const last = segments[segments.length - 1];
  const touchesBoundary =
    last &&
    typeof last.end === 'number' &&
    typeof last.start === 'number' &&
    last.end >= windowDurationSeconds - boundaryMarginSeconds;

  if (touchesBoundary && last.start >= minAdvanceSeconds) {
    return {
      segmentsToTranscribe: segments.slice(0, -1),
      carryOverOffsetSeconds: last.start,
    };
  }

  return {
    segmentsToTranscribe: segments,
    carryOverOffsetSeconds: null,
  };
}

/**
 * Trims a decoded AudioSample PCM slice so only frames inside `[windowStart, windowEnd]`
 * are kept, avoiding duplicate samples when a container packet starts slightly before `windowStart`.
 */
export function trimSampleToWindow(
  monoSamples,
  {
    sampleTimestamp = 0,
    sampleRate = 16_000,
    windowStart = 0,
    windowEnd = Infinity,
  } = {},
) {
  if (!(monoSamples instanceof Float32Array) || monoSamples.length === 0) {
    return new Float32Array(0);
  }
  const safeRate = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : 16_000;
  const sampleDuration = monoSamples.length / safeRate;
  const sampleEnd = sampleTimestamp + sampleDuration;

  if (sampleEnd <= windowStart || sampleTimestamp >= windowEnd) {
    return new Float32Array(0);
  }

  const trimLeftSeconds = Math.max(0, windowStart - sampleTimestamp);
  const trimRightSeconds = Number.isFinite(windowEnd) ? Math.max(0, sampleEnd - windowEnd) : 0;

  const startIndex = Math.min(monoSamples.length, Math.round(trimLeftSeconds * safeRate));
  const endIndex = Math.max(startIndex, monoSamples.length - Math.round(trimRightSeconds * safeRate));

  if (startIndex === 0 && endIndex === monoSamples.length) {
    return monoSamples;
  }
  return monoSamples.subarray(startIndex, endIndex);
}

/**
 * Returns true when an ONNX/WASM runtime error indicates a poisoned worker state
 * (e.g. OOM during initWasm) that requires terminating and restarting the Worker before retry.
 */
export function isFatalWasmMemoryError(message = '') {
  return /out of memory|initWasm|no available backend/i.test(String(message ?? ''));
}

/**
 * Translates raw ONNX/WASM memory crashes into plain Ukrainian guidance,
 * noting when partial results have already been saved in History.
 */
export function humanizeProcessingError(message = '', { hasPartial = false } = {}) {
  const raw = String(message ?? '').trim();
  if (isFatalWasmMemoryError(raw)) {
    return hasPartial
      ? 'Браузеру забракло пам’яті для продовження обробки. Вже розпізнану частину збережено в Історії.'
      : 'Браузеру забракло пам’яті для обробки цього файлу. Спробуйте повторити або обрати легшу модель.';
  }
  return raw || 'Не вдалося завершити розпізнавання.';
}
