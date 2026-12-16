import { isIosDevice } from './inferenceDevice.js';

const LANGUAGE_TO_BCP47 = {
  uk: 'uk-UA',
  en: 'en-US',
  pl: 'pl-PL',
  de: 'de-DE',
  fr: 'fr-FR',
  es: 'es-ES',
  it: 'it-IT',
  pt: 'pt-PT',
  nl: 'nl-NL',
  cs: 'cs-CZ',
  sk: 'sk-SK',
  ro: 'ro-RO',
  bg: 'bg-BG',
  hr: 'hr-HR',
  sr: 'sr-RS',
  sl: 'sl-SI',
  hu: 'hu-HU',
  tr: 'tr-TR',
  el: 'el-GR',
  sv: 'sv-SE',
  da: 'da-DK',
  no: 'nb-NO',
  fi: 'fi-FI',
  lt: 'lt-LT',
  lv: 'lv-LV',
  et: 'et-EE',
  ru: 'ru-RU',
  be: 'be-BY',
  ja: 'ja-JP',
  ko: 'ko-KR',
  zh: 'zh-CN',
  ar: 'ar-SA',
  he: 'he-IL',
  hi: 'hi-IN',
  vi: 'vi-VN',
  th: 'th-TH',
  id: 'id-ID',
  ca: 'ca-ES',
  kk: 'kk-KZ',
  ka: 'ka-GE',
};

export const SYSTEM_SPEECH_PRIVACY_NOTICE =
  'Системне розпізнавання може передавати аудіо для обробки сервісам вашого пристрою або браузера. Для повністю локального розпізнавання використовуйте Whisper.';

let activeSessionToken = 0;

/** Returns true on Apple devices (iPhone, iPad, iPod, macOS). */
export function isAppleDevice(nav = globalThis.navigator) {
  if (!nav || typeof nav !== 'object') return false;
  if (isIosDevice(nav)) return true;
  const userAgent = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  const platform = typeof nav.platform === 'string' ? nav.platform : '';
  return /Macintosh|Mac OS X/i.test(userAgent) || /^Mac/i.test(platform);
}

/** Detects Web Speech API support (SpeechRecognition / webkitSpeechRecognition) and Apple eligibility. */
export function detectSystemSpeechSupport(globalObj = globalThis, { appleOnly = false, nav } = {}) {
  const targetNav = nav ?? globalObj?.navigator;
  const appleDevice = isAppleDevice(targetNav);
  const standardCtor =
    globalObj && typeof globalObj.SpeechRecognition === 'function' ? globalObj.SpeechRecognition : null;
  const webkitCtor =
    globalObj && typeof globalObj.webkitSpeechRecognition === 'function'
      ? globalObj.webkitSpeechRecognition
      : null;
  const constructor = standardCtor ?? webkitCtor;
  const apiName = standardCtor ? 'SpeechRecognition' : webkitCtor ? 'webkitSpeechRecognition' : null;
  const apiSupported = Boolean(constructor);

  if (appleOnly && !appleDevice) {
    return {
      supported: false,
      apiSupported,
      appleDevice,
      apiName,
      constructor: null,
      reason: 'unsupported-platform',
    };
  }

  if (!constructor) {
    return {
      supported: false,
      apiSupported: false,
      appleDevice,
      apiName: null,
      constructor: null,
      reason: 'unsupported-browser',
    };
  }

  return {
    supported: true,
    apiSupported: true,
    appleDevice,
    apiName,
    constructor,
    reason: null,
  };
}

/**
 * Converts a catalog language ID (e.g. 'uk', 'en') into a BCP-47 SpeechRecognition tag.
 * Returns null for 'auto' or empty values — never passes 'auto' to SpeechRecognition.lang.
 */
export function resolveSpeechRecognitionLang(languageId) {
  if (typeof languageId !== 'string') return null;
  const trimmed = languageId.trim();
  if (!trimmed || trimmed.toLowerCase() === 'auto') return null;
  if (trimmed.includes('-')) return trimmed;
  const lower = trimmed.toLowerCase();
  return LANGUAGE_TO_BCP47[lower] ?? lower;
}

/** Maps Web Speech API error codes into clear, non-technical Ukrainian messages. */
export function mapSystemSpeechError(errorCode) {
  const code = typeof errorCode === 'string' ? errorCode.trim().toLowerCase() : 'unknown';

  switch (code) {
    case 'not-allowed':
    case 'service-not-allowed':
      return {
        code,
        recoverable: false,
        suggestWhisper: true,
        message:
          'Немає доступу до мікрофона або системного розпізнавання. Перевірте дозволи Safari чи оберіть локальний Whisper.',
      };
    case 'audio-capture':
      return {
        code,
        recoverable: false,
        suggestWhisper: true,
        message: 'Не вдалося підключити мікрофон. Перевірте, чи не зайнятий він іншим застосунком.',
      };
    case 'network':
      return {
        code,
        recoverable: false,
        suggestWhisper: true,
        message:
          'Немає з’єднання для системного розпізнавання. Перевірте інтернет або перейдіть на локальний Whisper.',
      };
    case 'language-not-supported':
      return {
        code,
        recoverable: false,
        suggestWhisper: true,
        message:
          'Системний розпізнавач не підтримує обрану мову. Оберіть іншу мову або перейдіть на локальний Whisper.',
      };
    case 'no-speech':
      return {
        code,
        recoverable: true,
        suggestWhisper: false,
        message: '',
      };
    case 'aborted':
      return {
        code,
        recoverable: false,
        suggestWhisper: false,
        message: 'Системний запис було перервано.',
      };
    default:
      return {
        code,
        recoverable: false,
        suggestWhisper: true,
        message: 'Системне розпізнавання тимчасово недоступне. Спробуйте ще раз або перейдіть на локальний Whisper.',
      };
  }
}

function normalizeForDedup(text) {
  return String(text ?? '')
    .trim()
    .replace(/\s+/g, ' ')
    .toLowerCase();
}

const PAUSE_SPLIT_SECONDS = 1.2;
const SENTENCE_END_PATTERN = /[.!?…]["»”’)]*$/;
const MAX_CONTINUOUS_WORDS = 18;
const MAX_CONTINUOUS_SECONDS = 6.0;

/**
 * Splits a long single-block Web Speech API transcript (typical on iOS Safari with continuous=true)
 * into clean timed cues using real-time interim word arrival timestamps, pause gaps, and sentence boundaries.
 * Short single-phrase utterances remain intact as one segment.
 */
export function splitTimedTranscript(
  rawText,
  wordTimeline = [],
  fallbackStartSec = 0,
  fallbackEndSec = 0,
) {
  const clean = String(rawText ?? '').trim().replace(/\s+/g, ' ');
  if (!clean) return [];

  const safeStart = Number.isFinite(fallbackStartSec) ? Math.max(0, fallbackStartSec) : 0;
  const safeEnd = Number.isFinite(fallbackEndSec) ? Math.max(safeStart, fallbackEndSec) : safeStart;
  const words = clean.split(' ').filter(Boolean);
  if (words.length === 0) return [];

  // Build a per-word arrival timestamp array from recorded interim checkpoints (or proportional fallback).
  const wordTimes = new Array(words.length);
  const validTimeline = Array.isArray(wordTimeline)
    ? wordTimeline.filter((t) => typeof t === 'number' && Number.isFinite(t) && t >= 0)
    : [];

  if (validTimeline.length >= 2) {
    const lastRecordedIdx = Math.min(words.length, validTimeline.length) - 1;
    for (let i = 0; i <= lastRecordedIdx; i += 1) {
      const prev = i > 0 ? wordTimes[i - 1] : safeStart;
      wordTimes[i] = Math.max(prev, validTimeline[i]);
    }
    const tailCount = words.length - 1 - lastRecordedIdx;
    if (tailCount > 0) {
      const tailStart = wordTimes[lastRecordedIdx];
      const tailSpan = Math.max(0, safeEnd - tailStart);
      for (let k = 1; k <= tailCount; k += 1) {
        wordTimes[lastRecordedIdx + k] = tailStart + (tailSpan * k) / tailCount;
      }
    }
  } else {
    const span = Math.max(0, safeEnd - safeStart);
    const totalChars = Math.max(1, words.reduce((sum, w) => sum + w.length, 0));
    let accChars = 0;
    for (let i = 0; i < words.length; i += 1) {
      wordTimes[i] = safeStart + (span * accChars) / totalChars;
      accChars += words[i].length;
    }
  }

  // Decide split indices based on real pauses, sentence punctuation, or very long uninterrupted runs.
  const chunks = [];
  let chunkStartIdx = 0;

  for (let i = 1; i < words.length; i += 1) {
    const chunkWordCount = i - chunkStartIdx;
    const prevWord = words[i - 1];
    const pauseGap = wordTimes[i] - wordTimes[i - 1];
    const chunkDuration = wordTimes[i] - wordTimes[chunkStartIdx];

    const isPauseBoundary = pauseGap >= PAUSE_SPLIT_SECONDS && chunkWordCount >= 2;
    const isSentenceBoundary =
      SENTENCE_END_PATTERN.test(prevWord) &&
      (chunkWordCount >= 4 || chunkDuration >= 1.5 || pauseGap >= 0.5);
    const isLongRunBoundary =
      chunkWordCount >= MAX_CONTINUOUS_WORDS && chunkDuration >= MAX_CONTINUOUS_SECONDS;

    if (isPauseBoundary || isSentenceBoundary || isLongRunBoundary) {
      chunks.push({ startIdx: chunkStartIdx, endIdx: i });
      chunkStartIdx = i;
    }
  }
  chunks.push({ startIdx: chunkStartIdx, endIdx: words.length });

  return chunks.map((chunk, idx) => {
    const text = words.slice(chunk.startIdx, chunk.endIdx).join(' ').trim();
    const startSec = idx === 0 ? Math.min(safeStart, wordTimes[chunk.startIdx]) : wordTimes[chunk.startIdx];
    const nextChunk = chunks[idx + 1];
    const rawEnd = nextChunk
      ? Math.max(wordTimes[chunk.endIdx - 1], Math.min(wordTimes[nextChunk.startIdx], safeEnd))
      : safeEnd;
    const endSec = rawEnd > startSec ? rawEnd : startSec + 0.4;
    return {
      startSeconds: Number(startSec.toFixed(2)),
      endSeconds: Number(endSec.toFixed(2)),
      text,
    };
  });
}

/**
 * Starts an isolated Live session backed by browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`).
 * Implements the same UI-facing callback contract as Local Whisper Live without touching Whisper or VAD.
 */
export async function startSystemSpeechSession({
  lang,
  languageId = '',
  globalObj = globalThis,
  appleOnly = false,
  nav,
  continuous,
  restartDelayMs = 250,
  stopTimeoutMs = 1200,
  maxConsecutiveEmptyRestarts = 5,
  dedupWindowMs = 1500,
  tickIntervalMs = 250,
  now = () => Date.now(),
  onStateChange = () => {},
  onSpeechState = () => {},
  onTick = () => {},
  onInterimChange = () => {},
  onFinalResult = () => {},
  onFatalError = () => {},
  onAutoStopped = () => {},
} = {}) {
  const support = detectSystemSpeechSupport(globalObj, { appleOnly, nav });
  if (!support.supported || !support.constructor) {
    throw new Error(
      support.reason === 'unsupported-platform'
        ? 'Системне розпізнавання доступне лише на пристроях Apple. Використовуйте локальний Whisper.'
        : 'Системне розпізнавання недоступне у цьому браузері. Відкрийте сайт у Safari або перейдіть на локальний Whisper.',
    );
  }

  const resolvedLang = resolveSpeechRecognitionLang(lang);
  if (!resolvedLang) {
    throw new Error(
      'Системне розпізнавання не підтримує автоматичне визначення мови. Оберіть конкретну мову або перейдіть на локальний Whisper.',
    );
  }

  if (activeSessionToken !== 0) {
    throw new Error('Попередня сесія запису ще активна. Завершіть її перед новим запуском.');
  }

  const sessionToken = now() + Math.random();
  activeSessionToken = sessionToken;

  const targetNav = nav ?? globalObj?.navigator;
  const userAgent = typeof targetNav?.userAgent === 'string' ? targetNav.userAgent : '';
  const isAndroid = /Android/i.test(userAgent);
  const useContinuous = typeof continuous === 'boolean' ? continuous : !isAndroid;

  const SpeechRecognitionCtor = support.constructor;
  const startedAtMs = now();

  let state = 'connecting';
  let currentInstance = null;
  let restartTimer = null;
  let stopTimeoutTimer = null;
  let tickTimer = null;
  let stopPromise = null;
  let resolveStopWait = null;
  let aborted = false;
  let fatalError = null;
  let utteranceSeq = 0;
  let consecutiveEmptyRestarts = 0;
  let instanceHadResult = false;
  let instanceProcessedFinalEnd = 0;
  let pendingInterimText = '';
  let pendingInterimStartSec = 0;
  let pendingInterimWordTimes = [];
  let lastEmittedNormalized = '';
  let lastEmittedAtMs = 0;

  const elapsedSeconds = () => Math.max(0, (now() - startedAtMs) / 1000);

  const setState = (next) => {
    if (state === next) return;
    state = next;
    onStateChange(next);
  };

  const clearTimers = () => {
    if (restartTimer !== null) {
      clearTimeout(restartTimer);
      restartTimer = null;
    }
    if (stopTimeoutTimer !== null) {
      clearTimeout(stopTimeoutTimer);
      stopTimeoutTimer = null;
    }
    if (tickTimer !== null) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
  };

  const detachInstance = (inst) => {
    if (!inst) return;
    inst.onstart = null;
    inst.onspeechstart = null;
    inst.onspeechend = null;
    inst.onresult = null;
    inst.onerror = null;
    inst.onend = null;
  };

  const releaseSessionLock = () => {
    if (activeSessionToken === sessionToken) {
      activeSessionToken = 0;
    }
  };

  const emitFinalSegment = (rawText, startSec, endSecOverride = null) => {
    const clean = String(rawText ?? '').trim().replace(/\s+/g, ' ');
    if (!clean) return false;
    const normalized = normalizeForDedup(clean);
    const ts = now();
    if (
      normalized &&
      normalized === lastEmittedNormalized &&
      ts - lastEmittedAtMs <= dedupWindowMs
    ) {
      return false;
    }
    lastEmittedNormalized = normalized;
    lastEmittedAtMs = ts;
    const endSec = endSecOverride !== null ? endSecOverride : elapsedSeconds();
    const safeStart = Math.min(startSec, endSec);
    utteranceSeq += 1;
    onFinalResult({
      utteranceId: utteranceSeq,
      startSeconds: Number(safeStart.toFixed(2)),
      endSeconds: Number(endSec.toFixed(2)),
      text: clean,
      language: languageId || resolvedLang.split('-')[0].toLowerCase(),
    });
    return true;
  };

  const emitTimedFinalBlock = (rawText, startSec, timelineSnapshot) => {
    const endSec = elapsedSeconds();
    const cues = splitTimedTranscript(rawText, timelineSnapshot, startSec, endSec);
    for (const cue of cues) {
      emitFinalSegment(cue.text, cue.startSeconds, cue.endSeconds);
    }
  };

  const updateInterimTimeline = (interimText) => {
    const words = String(interimText ?? '').trim().split(/\s+/).filter(Boolean);
    const tNow = elapsedSeconds();
    if (words.length === 0) {
      pendingInterimWordTimes = [];
      return;
    }
    if (words.length < pendingInterimWordTimes.length) {
      pendingInterimWordTimes = pendingInterimWordTimes.slice(0, words.length);
    }
    while (pendingInterimWordTimes.length < words.length) {
      pendingInterimWordTimes.push(tNow);
    }
  };

  const flushPendingInterimAsFinal = () => {
    const leftover = pendingInterimText.trim();
    const timelineSnapshot = pendingInterimWordTimes.slice();
    const startSec = pendingInterimStartSec;
    pendingInterimText = '';
    pendingInterimWordTimes = [];
    onInterimChange('');
    if (leftover) {
      emitTimedFinalBlock(leftover, startSec, timelineSnapshot);
    }
  };

  const finalizeStopped = () => {
    clearTimers();
    if (currentInstance) {
      detachInstance(currentInstance);
      currentInstance = null;
    }
    onSpeechState(false);
    releaseSessionLock();
    setState('stopped');
    if (resolveStopWait) {
      const done = resolveStopWait;
      resolveStopWait = null;
      done();
    }
  };

  const spawnInstance = () => {
    if (aborted || state === 'stopping' || state === 'stopped') return;
    if (currentInstance) {
      detachInstance(currentInstance);
      currentInstance = null;
    }

    const instance = new SpeechRecognitionCtor();
    instance.lang = resolvedLang;
    instance.continuous = useContinuous;
    instance.interimResults = true;
    instance.maxAlternatives = 1;

    instanceHadResult = false;
    instanceProcessedFinalEnd = 0;
    currentInstance = instance;

    instance.onstart = () => {
      if (aborted || currentInstance !== instance || state === 'stopping' || state === 'stopped') {
        return;
      }
      setState('listening');
    };

    instance.onspeechstart = () => {
      if (aborted || currentInstance !== instance) return;
      onSpeechState(true);
    };

    instance.onspeechend = () => {
      if (aborted || currentInstance !== instance) return;
      onSpeechState(false);
    };

    instance.onresult = (event) => {
      if (aborted || currentInstance !== instance) return;
      const results = event?.results;
      if (!results || typeof results.length !== 'number') return;

      const rawIndex = typeof event.resultIndex === 'number' && event.resultIndex >= 0 ? event.resultIndex : 0;
      const startIndex = Math.max(rawIndex, instanceProcessedFinalEnd);

      const finalPieces = [];
      const interimPieces = [];
      let highestFinalIndex = instanceProcessedFinalEnd;

      for (let i = startIndex; i < results.length; i += 1) {
        const entry = results[i];
        const transcript = entry?.[0]?.transcript ?? '';
        if (!transcript) continue;
        if (entry.isFinal) {
          finalPieces.push(transcript.trim());
          highestFinalIndex = i + 1;
        } else {
          interimPieces.push(transcript.trim());
        }
      }

      if (highestFinalIndex > instanceProcessedFinalEnd) {
        instanceProcessedFinalEnd = highestFinalIndex;
      }

      const finalJoined = finalPieces.filter(Boolean).join(' ').trim();
      const interimJoined = interimPieces.filter(Boolean).join(' ').trim();

      if (finalJoined || interimJoined) {
        instanceHadResult = true;
        consecutiveEmptyRestarts = 0;
      }

      if (finalJoined) {
        const segStart = pendingInterimText ? pendingInterimStartSec : elapsedSeconds();
        const timelineSnapshot = pendingInterimWordTimes.slice();
        pendingInterimText = '';
        pendingInterimWordTimes = [];
        emitTimedFinalBlock(finalJoined, segStart, timelineSnapshot);
      }

      if (interimJoined) {
        if (!pendingInterimText) {
          pendingInterimStartSec = elapsedSeconds();
          pendingInterimWordTimes = [];
        }
        pendingInterimText = interimJoined;
        updateInterimTimeline(interimJoined);
        onInterimChange(interimJoined);
      } else if (finalJoined) {
        pendingInterimText = '';
        pendingInterimWordTimes = [];
        onInterimChange('');
      }
    };

    instance.onerror = (event) => {
      if (aborted || currentInstance !== instance) return;
      const mapped = mapSystemSpeechError(event?.error);

      if (state === 'stopping' || state === 'stopped') {
        return;
      }

      if (mapped.recoverable) {
        return;
      }

      // Fatal error: stop cleanly without restarting, preserve already finalized text.
      fatalError = Object.assign(new Error(mapped.message), {
        code: mapped.code,
        suggestWhisper: mapped.suggestWhisper,
      });
      onSpeechState(false);
      // Guard against browsers that fire a fatal onerror without a trailing onend.
      if (stopTimeoutTimer === null) {
        stopTimeoutTimer = setTimeout(() => {
          stopTimeoutTimer = null;
          if (!fatalError || aborted || state === 'stopped') return;
          const err = fatalError;
          fatalError = null;
          flushPendingInterimAsFinal();
          finalizeStopped();
          onFatalError(err);
        }, 180);
      }
      try {
        instance.stop();
      } catch {
        // Ignore if browser already ended recognition before onerror.
      }
    };

    instance.onend = () => {
      if (aborted || currentInstance !== instance) return;
      detachInstance(instance);
      currentInstance = null;
      onSpeechState(false);

      if (state === 'stopping' || state === 'stopped') {
        flushPendingInterimAsFinal();
        finalizeStopped();
        return;
      }

      if (fatalError) {
        const err = fatalError;
        fatalError = null;
        flushPendingInterimAsFinal();
        finalizeStopped();
        onFatalError(err);
        return;
      }

      // Unexpected browser stop / pause timeout: preserve unfinalized interim text before restarting.
      if (pendingInterimText) {
        flushPendingInterimAsFinal();
      }

      if (!instanceHadResult) {
        consecutiveEmptyRestarts += 1;
      } else {
        consecutiveEmptyRestarts = 0;
      }

      if (consecutiveEmptyRestarts > maxConsecutiveEmptyRestarts) {
        finalizeStopped();
        onAutoStopped('Запис автоматично зупинено після тривалої паузи.');
        return;
      }

      setState('restarting');
      restartTimer = setTimeout(() => {
        restartTimer = null;
        if (aborted || state !== 'restarting') return;
        try {
          spawnInstance();
        } catch (restartErr) {
          const err =
            restartErr instanceof Error
              ? restartErr
              : new Error('Не вдалося продовжити системне розпізнавання після паузи.');
          finalizeStopped();
          onFatalError(err);
        }
      }, restartDelayMs);
    };

    instance.start();
  };

  try {
    onStateChange('connecting');
    spawnInstance();
  } catch (startErr) {
    clearTimers();
    if (currentInstance) {
      detachInstance(currentInstance);
      currentInstance = null;
    }
    releaseSessionLock();
    state = 'stopped';
    throw startErr instanceof Error
      ? startErr
      : new Error('Не вдалося запустити системне розпізнавання.');
  }

  tickTimer = setInterval(() => {
    if (aborted || state === 'stopped') return;
    onTick(elapsedSeconds());
  }, tickIntervalMs);

  function stop() {
    if (stopPromise) return stopPromise;
    if (state === 'stopped') return Promise.resolve();

    setState('stopping');
    if (restartTimer !== null) {
      clearTimeout(restartTimer);
      restartTimer = null;
    }

    stopPromise = new Promise((resolve) => {
      resolveStopWait = resolve;

      if (!currentInstance) {
        flushPendingInterimAsFinal();
        finalizeStopped();
        return;
      }

      stopTimeoutTimer = setTimeout(() => {
        stopTimeoutTimer = null;
        flushPendingInterimAsFinal();
        finalizeStopped();
      }, stopTimeoutMs);

      try {
        currentInstance.stop();
      } catch {
        flushPendingInterimAsFinal();
        finalizeStopped();
      }
    });

    return stopPromise;
  }

  function abort() {
    aborted = true;
    const inst = currentInstance;
    currentInstance = null;
    pendingInterimText = '';
    pendingInterimWordTimes = [];
    onInterimChange('');
    clearTimers();
    if (inst) {
      detachInstance(inst);
      try {
        inst.abort();
      } catch {
        // Ignore already-stopped browser recognition instances.
      }
    }
    onSpeechState(false);
    releaseSessionLock();
    setState('stopped');
    if (resolveStopWait) {
      const done = resolveStopWait;
      resolveStopWait = null;
      done();
    }
    return Promise.resolve();
  }

  return {
    engine: 'system',
    lang: resolvedLang,
    stop,
    abort,
    getState: () => state,
  };
}
