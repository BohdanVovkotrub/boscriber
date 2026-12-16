import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeWindowedGlobalProgress,
  concatByteChunks,
  DEFAULT_VIDEO_WINDOW_SECONDS,
  estimateActiveWindowRemainingSeconds,
  estimateConservativeRemainingSeconds,
  humanizeProcessingError,
  isFatalWasmMemoryError,
  MOBILE_ASR_WORKER_RECYCLE_WINDOWS,
  MOBILE_VIDEO_WINDOW_SECONDS,
  planNextWindowRange,
  resolveStreamingWindowSeconds,
  shouldRecycleAsrWorker,
  shouldUseWindowedAudioDecoding,
  splitTrailingBoundarySegments,
  trimSampleToWindow,
} from '../src/features/transcription/windowedAudio.js';

test('plans 60-second streaming video windows and absorbs tiny trailing tails', () => {
  assert.equal(DEFAULT_VIDEO_WINDOW_SECONDS, 60);

  // Short 36.5s video fits in a single final window
  assert.deepEqual(
    planNextWindowRange({ cursorSeconds: 0, totalDurationSeconds: 36.5 }),
    { startSeconds: 0, endSeconds: 36.5, isFinalWindow: true },
  );

  // 65s video absorbs the 5s tail into one window (<= 60 + 8)
  assert.deepEqual(
    planNextWindowRange({ cursorSeconds: 0, totalDurationSeconds: 65 }),
    { startSeconds: 0, endSeconds: 65, isFinalWindow: true },
  );

  // 150s video splits into 0..60 (non-final), 60..120 (non-final), 120..150 (final)
  assert.deepEqual(
    planNextWindowRange({ cursorSeconds: 0, totalDurationSeconds: 150 }),
    { startSeconds: 0, endSeconds: 60, isFinalWindow: false },
  );
  assert.deepEqual(
    planNextWindowRange({ cursorSeconds: 60, totalDurationSeconds: 150 }),
    { startSeconds: 60, endSeconds: 120, isFinalWindow: false },
  );
  assert.deepEqual(
    planNextWindowRange({ cursorSeconds: 120, totalDurationSeconds: 150 }),
    { startSeconds: 120, endSeconds: 150, isFinalWindow: true },
  );
});

test('defers boundary-crossing trailing speech segments to the next window without losing words or looping', () => {
  const segments = [
    { start: 2.0, end: 14.5 },
    { start: 18.0, end: 42.0 },
    { start: 54.2, end: 59.8 },
  ];

  // Non-final 60s window: last segment touches 60s boundary -> deferred to next window starting at 54.2s
  const split = splitTrailingBoundarySegments(segments, {
    windowDurationSeconds: 60,
    isFinalWindow: false,
  });
  assert.equal(split.segmentsToTranscribe.length, 2);
  assert.equal(split.carryOverOffsetSeconds, 54.2);

  // Final window: never defer anything
  const finalSplit = splitTrailingBoundarySegments(segments, {
    windowDurationSeconds: 60,
    isFinalWindow: true,
  });
  assert.equal(finalSplit.segmentsToTranscribe.length, 3);
  assert.equal(finalSplit.carryOverOffsetSeconds, null);

  // Continuous speech from 0.1s..60s: must NOT defer (guarantees forward progress)
  const continuous = splitTrailingBoundarySegments([{ start: 0.1, end: 59.9 }], {
    windowDurationSeconds: 60,
    isFinalWindow: false,
  });
  assert.equal(continuous.segmentsToTranscribe.length, 1);
  assert.equal(continuous.carryOverOffsetSeconds, null);
});

test('trims decoded audio sample overhang strictly to the requested window boundaries', () => {
  // 10 samples at 10 Hz -> 1.0s starting at timestamp 59.5s (covers 59.5..60.5s)
  const sample = new Float32Array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const rightWindow = trimSampleToWindow(sample, {
    sampleTimestamp: 59.5,
    sampleRate: 10,
    windowStart: 60.0,
    windowEnd: 120.0,
  });
  assert.deepEqual(Array.from(rightWindow), [5, 6, 7, 8, 9]);

  const leftWindow = trimSampleToWindow(sample, {
    sampleTimestamp: 59.5,
    sampleRate: 10,
    windowStart: 0,
    windowEnd: 60.0,
  });
  assert.deepEqual(Array.from(leftWindow), [0, 1, 2, 3, 4]);
});

test('detects fatal ONNX/WASM memory errors that require restarting a poisoned worker', () => {
  assert.equal(
    isFatalWasmMemoryError("no available backend found. ERR: [wasm] RangeError: Out of memory, [cpu] Error: previous call to 'initWasm()' failed."),
    true,
  );
  assert.equal(isFatalWasmMemoryError("Error: previous call to 'initWasm()' failed."), true);
  assert.equal(isFatalWasmMemoryError('Не вдалося визначити тривалість аудіофайлу.'), false);
});

test('selects windowed streaming for long or large audio files and keeps short clips direct', () => {
  // Short 51s M4A (~800 KB) stays on direct decode
  assert.equal(
    shouldUseWindowedAudioDecoding({ durationSeconds: 51, fileSizeBytes: 850_000 }),
    false,
  );
  // Long 40-min MP3 (58 MB) switches to 60s windowed streaming
  assert.equal(
    shouldUseWindowedAudioDecoding({ durationSeconds: 2390, fileSizeBytes: 58 * 1024 * 1024 }),
    true,
  );
  // Duration > 90s alone triggers windowed streaming even for low-bitrate voice notes
  assert.equal(
    shouldUseWindowedAudioDecoding({ durationSeconds: 120, fileSizeBytes: 1_200_000 }),
    true,
  );
  // Large uncompressed WAV (> 5 MB) triggers windowed streaming even if duration wasn't probed yet
  assert.equal(
    shouldUseWindowedAudioDecoding({ durationSeconds: 0, fileSizeBytes: 8 * 1024 * 1024 }),
    true,
  );
});

test('concatenates encoded audio packet chunks cleanly into one contiguous Uint8Array', () => {
  const part1 = new Uint8Array([0xff, 0xfb, 0x90]);
  const backing = new Uint8Array([0x00, 0x11, 0x22, 0x33, 0x44]);
  const part2 = backing.subarray(1, 4); // [0x11, 0x22, 0x33]
  const merged = concatByteChunks([part1, new Uint8Array(0), part2]);
  assert.deepEqual(Array.from(merged), [0xff, 0xfb, 0x90, 0x11, 0x22, 0x33]);
  assert.equal(concatByteChunks([]).byteLength, 0);
});

test('uses 30-second streaming windows on mobile browsers and 60-second windows on desktop', () => {
  assert.equal(MOBILE_VIDEO_WINDOW_SECONDS, 30);
  assert.equal(resolveStreamingWindowSeconds('ios'), 30);
  assert.equal(resolveStreamingWindowSeconds('android'), 30);
  assert.equal(resolveStreamingWindowSeconds('desktop'), 60);
});

test('computes strictly monotonic global progress across windows without resetting to null or 0', () => {
  const totalDuration = 2400; // 40 min
  // Window 1 starts (0..60s) with null local progress (VAD/lang step) -> stays >= 1%
  const w1Start = computeWindowedGlobalProgress({
    windowStart: 0,
    windowEnd: 60,
    totalDuration,
    localPercent: null,
    previousProgress: 1,
  });
  assert.equal(w1Start, 1);

  // Window 1 reaches 80% locally -> ~2% globally
  const w1Mid = computeWindowedGlobalProgress({
    windowStart: 0,
    windowEnd: 60,
    totalDuration,
    localPercent: 80,
    previousProgress: w1Start,
  });
  assert.ok(w1Mid >= 2 && w1Mid < 3);

  // Window 2 starts (60..120s) and emits null during language detection -> NEVER drops below previous!
  const w2Lang = computeWindowedGlobalProgress({
    windowStart: 60,
    windowEnd: 120,
    totalDuration,
    localPercent: null,
    previousProgress: w1Mid,
  });
  assert.ok(w2Lang >= w1Mid && w2Lang < 4);

  // Window 20 halfway through 40-min file (1200..1260s) -> ~51%
  const w20 = computeWindowedGlobalProgress({
    windowStart: 1200,
    windowEnd: 1260,
    totalDuration,
    localPercent: 50,
    previousProgress: 50,
  });
  assert.ok(w20 > 50 && w20 < 53);

  // Never exceeds 99% until full file finishes
  const lastWin = computeWindowedGlobalProgress({
    windowStart: 2340,
    windowEnd: 2400,
    totalDuration,
    localPercent: 100,
    previousProgress: 98,
  });
  assert.equal(lastWin, 99);
});

test('estimates conservative remaining time with a safety buffer and never under-promises', () => {
  // Too early (< 20s audio completed or < 4s elapsed) -> null
  assert.equal(
    estimateConservativeRemainingSeconds({ completedAudioSeconds: 10, totalAudioSeconds: 2400, elapsedSeconds: 3 }),
    null,
  );

  // 40-min file taking ~9 min total (13.5s per 60s window): raw remaining after 60s is 526.5s (~8.8 min)
  const earlyEta = estimateConservativeRemainingSeconds({
    completedAudioSeconds: 60,
    totalAudioSeconds: 2400,
    elapsedSeconds: 13.5,
  });
  assert.ok(earlyEta !== null);
  assert.ok(earlyEta > 527, `expected buffered ETA > raw 527s, got ${earlyEta}`);
  assert.ok(earlyEta <= 700);

  // Near the end (90% done, 54s raw remaining) still applies >= 15% buffer (> 60s)
  const lateEta = estimateConservativeRemainingSeconds({
    completedAudioSeconds: 2160,
    totalAudioSeconds: 2400,
    elapsedSeconds: 486,
  });
  assert.ok(lateEta !== null);
  assert.ok(lateEta >= Math.ceil(54 * 1.15));
});

test('recycles ASR worker periodically on mobile browsers to prevent WASM arena fragmentation', () => {
  assert.equal(MOBILE_ASR_WORKER_RECYCLE_WINDOWS, 10);
  assert.equal(shouldRecycleAsrWorker({ platform: 'ios', windowsProcessed: 0 }), false);
  assert.equal(shouldRecycleAsrWorker({ platform: 'ios', windowsProcessed: 9 }), false);
  assert.equal(shouldRecycleAsrWorker({ platform: 'ios', windowsProcessed: 10 }), true);
  assert.equal(shouldRecycleAsrWorker({ platform: 'android', windowsProcessed: 20 }), true);
  assert.equal(shouldRecycleAsrWorker({ platform: 'desktop', windowsProcessed: 10 }), false);
});

test('translates raw ONNX/WASM memory errors into clear Ukrainian messages', () => {
  const rawOom = "no available backend found. ERR: [wasm] RangeError: Out of memory, [cpu] Error: previous call to 'initWasm()' failed.";
  const withPartial = humanizeProcessingError(rawOom, { hasPartial: true });
  assert.match(withPartial, /пам’яті/i);
  assert.match(withPartial, /Історії/i);
  assert.doesNotMatch(withPartial, /initWasm/);

  const withoutPartial = humanizeProcessingError(rawOom, { hasPartial: false });
  assert.match(withoutPartial, /пам’яті/i);
  assert.doesNotMatch(withoutPartial, /Історії/i);

  assert.equal(humanizeProcessingError('Не вдалося прочитати файл.'), 'Не вдалося прочитати файл.');
});

test('computes sleep-proof ETA from recent active windows and ignores screen-lock pauses', () => {
  // Normal pace: 30s audio takes 45s active wall time (1.5x real-time)
  const samplesWithSleep = [
    { audioSeconds: 30, wallSeconds: 45, interruptedByHidden: false },
    { audioSeconds: 30, wallSeconds: 45, interruptedByHidden: false },
    // Screen was locked for 20 minutes during window 3!
    { audioSeconds: 30, wallSeconds: 1245, interruptedByHidden: true },
    { audioSeconds: 30, wallSeconds: 45, interruptedByHidden: false },
  ];

  // Remaining audio: 2400 - 120 = 2280s -> raw active remaining = 2280 * 1.5 = 3420s -> buffered ~4378s (~73 min)
  const eta = estimateActiveWindowRemainingSeconds({
    samples: samplesWithSleep,
    completedAudioSeconds: 120,
    totalAudioSeconds: 2400,
  });
  assert.ok(eta !== null);
  // Must NOT be inflated by the 1245s sleep window (which would have yielded > 15000s!)
  assert.ok(eta > 3420 && eta < 4600, `expected sleep-proof buffered ETA ~4378s, got ${eta}`);

  // If ONLY sleep-interrupted samples exist so far -> returns null instead of a bogus spike
  assert.equal(
    estimateActiveWindowRemainingSeconds({
      samples: [{ audioSeconds: 30, wallSeconds: 900, interruptedByHidden: true }],
      completedAudioSeconds: 30,
      totalAudioSeconds: 2400,
    }),
    null,
  );
});
