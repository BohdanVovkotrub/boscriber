export const CAT_SCENES = {
  working: {
    mood: 'working',
    caption: 'Все ок, я працюю',
    idleAnimation: 'work',
  },
  juggle: {
    mood: 'juggle',
    caption: 'Нічого не зависло, все ок',
    idleAnimation: 'bounce',
  },
  fast: {
    mood: 'fast',
    caption: 'Ого, як швидко!',
    idleAnimation: 'zippy',
  },
  waiting: {
    mood: 'waiting',
    caption: 'Очікую…',
    idleAnimation: 'sway',
  },
  stretch: {
    mood: 'stretch',
    caption: 'Спокійно, процес іде',
    idleAnimation: 'breathe',
  },
  pacing: {
    mood: 'pacing',
    caption: 'Усе гаразд, процес іде',
    idleAnimation: 'work',
  },
  scratch: {
    mood: 'scratch',
    caption: 'Не поспішаю, але працюю',
    idleAnimation: 'sway',
  },
  coffee: {
    mood: 'coffee',
    caption: 'І ти попий кави',
    idleAnimation: 'sip',
  },
  sausage: {
    mood: 'sausage',
    caption: 'Ммм… ой, усе працює!',
    idleAnimation: 'work',
  },
  litter: {
    mood: 'litter',
    caption: 'Відійшов у справах…',
    idleAnimation: 'breathe',
  },
  smoke: {
    mood: 'smoke',
    caption: 'Усе під контролем, ще крутиться',
    idleAnimation: 'sip',
  },
  sad: {
    mood: 'sad',
    caption: 'Щось довгенько, але все ок',
    idleAnimation: 'breathe',
  },
  rug: {
    mood: 'rug',
    caption: 'Можна не дивитися в екран',
    idleAnimation: 'sway',
  },
  box: {
    mood: 'box',
    caption: 'Усе під контролем',
    idleAnimation: 'lean',
  },
  tired: {
    mood: 'tired',
    caption: 'Я теж втомився чекати, але все ок',
    idleAnimation: 'breathe',
  },
  annoyed: {
    mood: 'annoyed',
    caption: 'Ну скільки ж можна… але все ще крутиться',
    idleAnimation: 'jitter',
  },
  almost: {
    mood: 'almost',
    caption: 'О, скоро буде результат…',
    idleAnimation: 'lean',
  },
  excited: {
    mood: 'excited',
    caption: 'О, скоро буде результат!!!',
    idleAnimation: 'bounce',
  },
  'error-shock': {
    mood: 'error-shock',
    caption: 'Трясця! Сам не очікував отримати помилку',
    idleAnimation: 'jitter',
  },
  'error-panic': {
    mood: 'error-panic',
    caption: 'Блін, помилка!! Аааааа',
    idleAnimation: 'panic',
  },
};

export const ALL_CAT_MOODS = Object.keys(CAT_SCENES);

const START_VARIANTS = [
  CAT_SCENES.working,
  CAT_SCENES.juggle,
  CAT_SCENES.box,
];

const EARLY_WAIT_VARIANTS = [
  CAT_SCENES.waiting,
  CAT_SCENES.stretch,
  CAT_SCENES.scratch,
  CAT_SCENES.pacing,
];

const BREAK_VARIANTS = [
  CAT_SCENES.coffee,
  CAT_SCENES.sausage,
  CAT_SCENES.rug,
  CAT_SCENES.litter,
  CAT_SCENES.box,
];

const TIRED_VARIANTS = [
  CAT_SCENES.tired,
  CAT_SCENES.sad,
  CAT_SCENES.rug,
];

const ANNOYED_VARIANTS = [
  CAT_SCENES.annoyed,
  CAT_SCENES.smoke,
  CAT_SCENES.pacing,
];

const ALMOST_CAPTIONS = [
  'Ще хвилинку — скоро буде результат…',
  'О, скоро буде результат…',
];

const EXCITED_CAPTIONS = [
  'Секундочку, вже майже готово!',
  'О, скоро буде результат!!!',
];

function pickVariant(list, seed) {
  const index = Math.abs(Math.floor(seed)) % list.length;
  return list[index];
}

/**
 * Computes non-linear (logarithmic) patience thresholds scaled by audio duration,
 * capped at realistic human fatigue ceilings (tired <= 5 min, annoyed <= 8.5 min).
 */
export function computeWaitThresholds(durationSeconds = null) {
  const safeDuration =
    typeof durationSeconds === 'number' && Number.isFinite(durationSeconds) && durationSeconds > 60
      ? durationSeconds
      : 60;
  const scale = safeDuration > 60
    ? Math.min(2.3, 1 + 0.42 * Math.log2(safeDuration / 60))
    : 1;

  return {
    calmEnd: Math.min(Math.round(25 * scale), 55),
    breakStart: Math.min(Math.round(60 * scale), 130),
    tiredStart: Math.min(Math.round(135 * scale), 300),
    annoyedStart: Math.min(Math.round(240 * scale), 510),
  };
}

/**
 * Calculates how many seconds of boredom/irritation are relieved when a new
 * partial transcript fragment arrives, proportional to the volume of new text.
 */
export function computePartialReliefSeconds(deltaChars = 0) {
  const chars = Math.max(0, Math.floor(Number(deltaChars) || 0));
  if (chars === 0) return 0;
  return Math.min(75, Math.round(10 + chars * 0.28));
}

/**
 * Estimates remaining seconds from real measured progress; returns null when
 * progress is absent or too early to extrapolate honestly.
 */
export function estimateRemainingSeconds({ percent = null, elapsedSeconds = 0 } = {}) {
  if (
    typeof percent !== 'number' ||
    !Number.isFinite(percent) ||
    percent <= 5 ||
    percent >= 100 ||
    elapsedSeconds < 4
  ) {
    return null;
  }
  return elapsedSeconds * ((100 - percent) / percent);
}

/**
 * Resolves the doodle cat scene and honest caption for the current state.
 * Scales wait expectations non-linearly by file duration, relieves boredom
 * when new partial text arrives, paces scene rotation calmly (~38–45s),
 * and only uses "секундочку / хвилинку / скоро" when truly near completion.
 */
export function resolveCatScene({
  phase = 'idle',
  percent = null,
  elapsedSeconds = 0,
  effectiveWaitSeconds = null,
  durationSeconds = null,
  remainingSeconds: explicitRemainingSeconds = null,
  hasError = false,
  errorVariant = 0,
  sessionSeed = 0,
} = {}) {
  if (hasError) {
    return Math.abs(errorVariant) % 2 === 0 ? CAT_SCENES['error-shock'] : CAT_SCENES['error-panic'];
  }

  const hasPercent = typeof percent === 'number' && Number.isFinite(percent);
  const remainingSeconds =
    typeof explicitRemainingSeconds === 'number' && Number.isFinite(explicitRemainingSeconds)
      ? Math.max(0, explicitRemainingSeconds)
      : estimateRemainingSeconds({ percent, elapsedSeconds });
  const isLongRecording =
    typeof durationSeconds === 'number' && Number.isFinite(durationSeconds) && durationSeconds >= 180;

  if (hasPercent) {
    const excitedThreshold = isLongRecording ? 92 : 90;
    const almostThreshold = isLongRecording ? 82 : 72;
    const excitedAllowed =
      percent >= excitedThreshold &&
      (isLongRecording
        ? remainingSeconds !== null && remainingSeconds <= 20
        : remainingSeconds === null || remainingSeconds <= 18);
    if (excitedAllowed) {
      return {
        ...CAT_SCENES.excited,
        caption: pickVariant(EXCITED_CAPTIONS, sessionSeed),
      };
    }
    const almostAllowed =
      percent >= almostThreshold &&
      (isLongRecording
        ? remainingSeconds !== null && remainingSeconds <= 55
        : remainingSeconds === null || remainingSeconds <= 55);
    if (almostAllowed) {
      return {
        ...CAT_SCENES.almost,
        caption: pickVariant(ALMOST_CAPTIONS, sessionSeed),
      };
    }
    if (percent >= 25 && elapsedSeconds <= 5) {
      return CAT_SCENES.fast;
    }
  }

  if (phase === 'preparing' || phase === 'processing' || phase === 'transcribing' || phase === 'clearing') {
    const thresholds = computeWaitThresholds(durationSeconds);
    const rawEffective =
      typeof effectiveWaitSeconds === 'number' && Number.isFinite(effectiveWaitSeconds)
        ? Math.max(0, effectiveWaitSeconds)
        : Math.max(0, elapsedSeconds);
    // Even with occasional partial trickles, long total waits (> 6 min) retain baseline fatigue.
    const waitScore = elapsedSeconds >= 360
      ? Math.max(rawEffective, Math.round(elapsedSeconds * 0.4))
      : rawEffective;

    if (waitScore >= thresholds.annoyedStart) {
      const step = Math.floor((waitScore - thresholds.annoyedStart) / 45);
      return pickVariant(ANNOYED_VARIANTS, sessionSeed + step);
    }
    if (waitScore >= thresholds.tiredStart) {
      const step = Math.floor((waitScore - thresholds.tiredStart) / 42);
      return pickVariant(TIRED_VARIANTS, sessionSeed + step);
    }
    if (waitScore >= thresholds.breakStart) {
      const step = Math.floor((waitScore - thresholds.breakStart) / 38);
      return pickVariant(BREAK_VARIANTS, sessionSeed * 2 + step);
    }
    if (waitScore >= thresholds.calmEnd) {
      const step = Math.floor((waitScore - thresholds.calmEnd) / 40);
      return pickVariant(EARLY_WAIT_VARIANTS, sessionSeed + step);
    }
    return pickVariant(START_VARIANTS, sessionSeed);
  }

  return CAT_SCENES.working;
}

const WALK_TRANSITION_MOODS = new Set(['coffee', 'litter', 'smoke', 'rug', 'sausage', 'box']);
const POP_TRANSITION_MOODS = new Set(['excited', 'fast', 'juggle', 'pacing']);

/**
 * Selects a smooth cartoon choreography transition between ANY two cat poses
 * so state changes feel like one continuous animated short film.
 */
export function resolveCatTransition(fromMood, toMood) {
  if (!fromMood || fromMood === toMood) return 'none';
  if (toMood === 'error-shock' || toMood === 'error-panic' || toMood === 'annoyed') return 'jolt-shake';
  if (WALK_TRANSITION_MOODS.has(fromMood) || WALK_TRANSITION_MOODS.has(toMood)) {
    return 'walk-out-in';
  }
  if (POP_TRANSITION_MOODS.has(toMood)) return 'pop-bounce';
  return 'morph-breath';
}
