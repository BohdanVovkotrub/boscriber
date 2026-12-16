const DEFAULT_MAX_SECONDS = 30;
const DEFAULT_MIN_CUT_SECONDS = 15;
const DEFAULT_VAD_FRAME_SECONDS = 0.096;

/** Normalizes VAD timestamps and accounts for audio included by pre-speech padding. */
export function normalizeVadSpeechRegions(vadSegments, vadSampleRate = 16_000) {
  if (!Number.isFinite(vadSampleRate) || vadSampleRate <= 0) {
    throw new RangeError('VAD sample rate must be a positive number.');
  }

  return vadSegments.map((segment) => {
    const end = segment.end;
    const audioDurationMs = segment.audio instanceof Float32Array
      ? segment.audio.length / vadSampleRate * 1000
      : NaN;
    return {
      ...segment,
      start: Number.isFinite(audioDurationMs) ? end - audioDurationMs : segment.start,
      end,
    };
  });
}

/**
 * Splits long VAD regions at the lowest Silero score in WhisperX's min-cut
 * search window. Segment times are seconds; VAD input times are milliseconds.
 */
export function splitLongSpeechRegions(
  vadSegments,
  speechScores,
  {
    maxSeconds = DEFAULT_MAX_SECONDS,
    minCutSeconds = DEFAULT_MIN_CUT_SECONDS,
    frameSeconds = DEFAULT_VAD_FRAME_SECONDS,
  } = {},
) {
  validateLimits(maxSeconds, minCutSeconds, frameSeconds);
  const regions = [];

  vadSegments.forEach((segment, sourceSegmentIndex) => {
    let start = segment.start / 1000;
    const end = segment.end / 1000;
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;

    while (end - start > maxSeconds) {
      const remaining = end - start;
      const searchStart = start + minCutSeconds;
      const searchEnd = Math.min(start + maxSeconds, end - minCutSeconds);
      const cut = findQuietestBoundary(speechScores, searchStart, searchEnd, frameSeconds);
      const cutTime = cut ?? Math.min(start + maxSeconds, start + remaining / 2);

      if (cutTime <= start || cutTime >= end) {
        throw new Error('Не вдалося знайти допустиму межу поділу мовлення.');
      }

      regions.push({
        start,
        end: cutTime,
        sourceSegmentIndex,
        boundary: cut === null ? 'fallback' : 'min-vad-score',
      });
      start = cutTime;
    }

    regions.push({ start, end, sourceSegmentIndex, boundary: 'vad' });
  });

  return regions;
}

/**
 * Merges neighbouring regions by their full time span, retaining the original
 * audio (including pauses) between them. In Auto mode only equal, known
 * language labels may be merged.
 */
export function mergeSpeechRegions(
  regions,
  samples,
  sampleRate,
  maxSeconds = DEFAULT_MAX_SECONDS,
  { languageAware = false } = {},
) {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0 || !Number.isFinite(maxSeconds) || maxSeconds <= 0) {
    throw new RangeError('Sample rate and maximum duration must be positive numbers.');
  }

  const merged = [];
  let current = null;

  const flush = () => {
    if (!current) return;
    const startSample = Math.max(0, Math.round(current.start * sampleRate));
    const endSample = Math.min(samples.length, Math.round(current.end * sampleRate));
    merged.push({
      ...current,
      audio: samples.subarray(startSample, endSample),
    });
    current = null;
  };

  for (const region of regions) {
    if (!Number.isFinite(region.start) || !Number.isFinite(region.end) || region.end <= region.start) continue;

    const sameLanguage = !languageAware || (
      Boolean(current?.language) && Boolean(region.language) && current.language === region.language
    );
    const fits = current && region.end - current.start <= maxSeconds;

    if (current && fits && sameLanguage) {
      current.end = region.end;
      current.sourceSegmentIndexes.push(region.sourceSegmentIndex);
      current.boundaries.push(region.boundary);
      continue;
    }

    flush();
    current = {
      start: region.start,
      end: region.end,
      sourceSegmentIndex: region.sourceSegmentIndex,
      sourceSegmentIndexes: [region.sourceSegmentIndex],
      boundary: region.boundary,
      boundaries: [region.boundary],
      ...(region.language ? { language: region.language } : {}),
    };
  }

  flush();
  return merged;
}

function findQuietestBoundary(scores, startSeconds, endSeconds, frameSeconds) {
  if (!Array.isArray(scores) || scores.length === 0 || endSeconds < startSeconds) return null;

  const firstFrame = Math.max(1, Math.ceil(startSeconds / frameSeconds));
  const lastFrame = Math.min(scores.length - 1, Math.floor(endSeconds / frameSeconds));
  if (firstFrame > lastFrame) return null;

  let bestFrame = firstFrame;
  let bestScore = Number.isFinite(scores[firstFrame]) ? scores[firstFrame] : Number.POSITIVE_INFINITY;
  for (let frame = firstFrame + 1; frame <= lastFrame; frame++) {
    const score = scores[frame];
    if (Number.isFinite(score) && score < bestScore) {
      bestScore = score;
      bestFrame = frame;
    }
  }

  return Number.isFinite(bestScore) ? bestFrame * frameSeconds : null;
}

function validateLimits(maxSeconds, minCutSeconds, frameSeconds) {
  if (
    !Number.isFinite(maxSeconds) || maxSeconds <= 0 ||
    !Number.isFinite(minCutSeconds) || minCutSeconds <= 0 || minCutSeconds > maxSeconds / 2 ||
    !Number.isFinite(frameSeconds) || frameSeconds <= 0
  ) {
    throw new RangeError('Invalid VAD cut and merge limits.');
  }
}
