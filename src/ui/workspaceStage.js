/**
 * Resolves the active progressive-disclosure stage for the zero-friction workflow.
 * There is no technical onboarding barrier: users immediately land on the 3 primary actions.
 */
export function resolveWorkspaceStage({
  activity = 'idle',
  hasTranscript = false,
  viewingResult = true,
} = {}) {
  if (activity === 'recording') return 'recording';
  if (activity === 'live') return 'live';
  if (activity === 'preparing-audio' || activity === 'transcribing') return 'transcribing';
  if (activity === 'loading-model' || activity === 'clearing-cache') return 'preparing';
  if (hasTranscript && viewingResult) return 'result';
  return 'ready';
}

/**
 * Resolves the back-button label and exit transition for the Result screen
 * so users always return to where they came from (History, reverse-Live, or Home).
 */
export function resolveResultNavigation(origin = 'file') {
  if (origin === 'history') {
    return { backLabel: 'Історія', exitMode: 'pop-to-history' };
  }
  if (origin === 'live') {
    return { backLabel: 'Новий запис', exitMode: 'reverse-live' };
  }
  return { backLabel: 'Новий запис', exitMode: 'pop-to-home' };
}

/**
 * Formats a clean, non-technical model label for the Settings dropdown
 * without raw parameter counts or truncated warnings.
 */
export function formatModelOptionLabel({ label = '', cached = false, risky = false } = {}) {
  const shortName = label ? label.split(' · ')[0].trim() : 'Модель';
  const prefix = cached ? '✓ ' : '';
  const suffix = risky ? ' · важка' : '';
  return `${prefix}${shortName}${suffix}`;
}

/**
 * Formats the quiet two-line recognition config status:
 * - Whisper mode: line 1 "Small · CPU", line 2 "Мова: Авто"
 * - System mode (Apple): line 1 "Системний · Файли: Small", line 2 "Мова: Ukrainian" (or language warning if Auto)
 */
export function formatConfigStatusParts({
  modelLabel = '',
  languageLabel = 'Авто',
  devicePreference = 'auto',
  inferenceDevice = null,
  platform = 'desktop',
  webgpuAvailable = false,
  hybridGpuSplitActive = false,
  liveEngine = 'whisper',
  systemSpeechAvailable = false,
} = {}) {
  const shortModel = modelLabel ? modelLabel.split(' · ')[0].trim() : 'Модель…';
  const rawLang = languageLabel ? languageLabel.split(' (')[0].trim() : 'Авто';
  const isAutoLang = /^автоматично$/i.test(rawLang) || /^авто$/i.test(rawLang);
  const shortLang = isAutoLang ? 'Авто' : rawLang;

  if (liveEngine === 'system') {
    if (!systemSpeechAvailable) {
      return {
        modelEngine: 'Системний (недоступний)',
        languageLine: `Мова: ${shortLang}`,
      };
    }
    return {
      modelEngine: 'Системний',
      languageLine: isAutoLang ? 'Мова: оберіть для запису' : `Мова: ${shortLang}`,
    };
  }

  let engineLabel = 'CPU';
  if (inferenceDevice === 'webgpu') {
    engineLabel = 'GPU';
  } else if (inferenceDevice === 'wasm') {
    engineLabel = 'CPU';
  } else if (devicePreference === 'webgpu') {
    engineLabel = 'GPU';
  } else if (devicePreference === 'wasm') {
    engineLabel = 'CPU';
  } else if ((platform !== 'ios' || hybridGpuSplitActive) && webgpuAvailable) {
    engineLabel = 'GPU';
  }
  return {
    modelEngine: `${shortModel} · ${engineLabel}`,
    languageLine: `Мова: ${shortLang}`,
  };
}

/**
 * Formats a quiet one-line summary of the active recognition config
 * (e.g. "Small · GPU · Мова: Авто").
 */
export function formatCompactConfigSummary(options = {}) {
  const { modelEngine, languageLine } = formatConfigStatusParts(options);
  return `${modelEngine} · ${languageLine}`;
}

/**
 * Returns true only when every local dependency required for offline recognition is present:
 * active Service Worker + cached shell/config/VAD assets + complete model runtime assets
 * (encoder, decoder, config.json, tokenizer, preprocessor_config.json).
 */
export function computeOfflineReadiness({
  swStatus = 'installing',
  shellAssetsReady = false,
  selectedModelOfflineReady = false,
} = {}) {
  return Boolean(swStatus === 'ready' && shellAssetsReady && selectedModelOfflineReady);
}

/** Translates raw Worker status strings into brief, plain-language Ukrainian steps. */
export function humanizeWorkerStep(rawStatus = '', options = {}) {
  if (!rawStatus) return '';
  const windowed = Boolean(options?.windowed);

  if (/витягую аудіодоріжку/i.test(rawStatus)) return 'Витягую аудіо з відео';
  if (/читаю аудіо/i.test(rawStatus)) return 'Читаю аудіо';
  if (/кодування аудіосегментів/i.test(rawStatus)) return 'Кодування аудіосегментів';
  if (/розпізнавання тексту/i.test(rawStatus)) return 'Розпізнавання тексту';

  if (windowed) {
    if (/визначення мови сегмента/i.test(rawStatus)) return 'Визначаю мову аудіо сегмента';
    if (
      /визначення мовленнєвих реплік|знайдено мовленнєвих сегментів|мову визначено|розпізнавання|wasm/i.test(
        rawStatus,
      )
    ) {
      return 'Розшифровую сегмент';
    }
    return '';
  }

  if (/визначення мовленнєвих реплік/i.test(rawStatus)) return 'Шукаю мовлення у записі';
  if (/знайдено мовленнєвих сегментів/i.test(rawStatus)) return 'Готую фрагменти мовлення';
  const langMatch = rawStatus.match(/визначення мови сегмента\s+(\d+)\s+з\s+(\d+)/i);
  if (langMatch) return `Визначаю мову (${langMatch[1]} з ${langMatch[2]})`;
  if (/мову визначено/i.test(rawStatus)) return 'Починаю розшифровку';
  if (/розпізнавання/i.test(rawStatus)) return 'Перетворюю голос на текст';
  if (/wasm/i.test(rawStatus)) return 'Продовжую обробку';
  return '';
}

/**
 * Formats a media file duration into an adaptive human-readable Ukrainian label:
 * - < 1 min -> "51 с" (or "< 1 с")
 * - 1..9 min -> "2 хв 15 с" (or "2 хв")
 * - 10..59 min -> rounded minutes ("40 хв")
 * - >= 1 hour -> "1 год 15 хв" (or "1 год")
 */
export function formatMediaDuration(durationSeconds = null) {
  if (typeof durationSeconds !== 'number' || !Number.isFinite(durationSeconds) || durationSeconds < 0) {
    return '';
  }
  if (durationSeconds > 0 && durationSeconds < 1) {
    return '< 1 с';
  }
  const roundedSeconds = Math.round(durationSeconds);
  if (roundedSeconds < 60) {
    return `${roundedSeconds} с`;
  }
  if (roundedSeconds < 600) {
    const minutes = Math.floor(roundedSeconds / 60);
    const seconds = roundedSeconds % 60;
    return seconds > 0 ? `${minutes} хв ${seconds} с` : `${minutes} хв`;
  }
  const totalMinutes = Math.round(roundedSeconds / 60);
  if (totalMinutes < 60) {
    return `${totalMinutes} хв`;
  }
  const hours = Math.floor(totalMinutes / 60);
  const remMinutes = totalMinutes % 60;
  return remMinutes > 0 ? `${hours} год ${remMinutes} хв` : `${hours} год`;
}

/**
 * Formats a conservative measured remaining time into a concise Ukrainian hint in minutes.
 * Returns an empty string when no reliable measurement is available yet.
 */
export function formatRemainingMinutesHint(remainingSeconds = null) {
  if (typeof remainingSeconds !== 'number' || !Number.isFinite(remainingSeconds) || remainingSeconds <= 0) {
    return '';
  }
  if (remainingSeconds < 60) {
    return 'Залишилось менше хвилини';
  }
  const minutes = Math.ceil(remainingSeconds / 60);
  return `Залишилось приблизно ${minutes} хв`;
}

/** Gives a brief, honest qualitative wait expectation without fake countdowns. */
export function estimateWaitHint({
  durationSeconds = null,
  platform = 'desktop',
  devicePreference = 'auto',
  webgpuAvailable = false,
  modelId = '',
} = {}) {
  const isFastGpu =
    platform !== 'ios' &&
    (devicePreference === 'webgpu' || (devicePreference === 'auto' && webgpuAvailable));
  const isHeavyModel = /(medium|large)/i.test(modelId);

  if (isFastGpu && !isHeavyModel) {
    if (durationSeconds !== null && durationSeconds > 600) return 'Триватиме кілька хвилин';
    return durationSeconds !== null && durationSeconds > 180 ? 'Близько хвилини' : 'Займе кілька секунд';
  }
  if (isFastGpu && isHeavyModel) {
    if (durationSeconds !== null && durationSeconds > 300) return 'Триватиме кілька хвилин';
    return durationSeconds !== null && durationSeconds > 90 ? 'Близько хвилини' : 'Займе кілька секунд';
  }
  // WASM / mobile CPU path
  if (durationSeconds !== null && durationSeconds <= 15 && !isHeavyModel) {
    return 'Займе кілька секунд';
  }
  if (durationSeconds !== null && durationSeconds <= 35 && !isHeavyModel) {
    return 'Близько хвилини';
  }
  return 'Триватиме кілька хвилин';
}

/**
 * Formats user-facing progress strictly separating preparation (model download/load)
 * from audio decoding and actual transcription. Never fabricates percentages when
 * measurable data is unavailable.
 */
export function formatProgressDisplay({
  activity = 'idle',
  progress = null,
  progressSource = null,
  modelName = '',
  workerStatus = '',
  windowed = false,
} = {}) {
  const hasRealPercent = typeof progress === 'number' && Number.isFinite(progress) && progress >= 0 && progress <= 100;
  const percent = hasRealPercent ? Math.round(progress) : null;
  const shortModel = modelName ? modelName.split(' · ')[0].trim() : '';

  if (activity === 'clearing-cache') {
    return { phase: 'clearing', label: 'Очищення сховища…', stepDetail: '', percent: null };
  }

  if (progressSource === 'model-download') {
    return {
      phase: 'preparing',
      label: shortModel ? `Завантажую модель ${shortModel}` : 'Завантажую модель',
      stepDetail: '',
      percent,
    };
  }

  if (activity === 'loading-model') {
    return {
      phase: 'preparing',
      label: shortModel ? `Завантажую модель ${shortModel}` : 'Завантажую модель',
      stepDetail: '',
      percent: null,
    };
  }

  if (activity === 'preparing-audio') {
    return {
      phase: 'processing',
      label: 'Обробка аудіо…',
      stepDetail: 'Читаю аудіозапис',
      percent: null,
    };
  }

  if (activity === 'transcribing') {
    const stepDetail = humanizeWorkerStep(workerStatus, { windowed });
    if (progressSource === 'transcription' && percent !== null) {
      return {
        phase: 'transcribing',
        label: 'Розпізнавання',
        stepDetail: stepDetail || (windowed ? 'Розшифровую сегмент' : 'Перетворюю голос на текст'),
        percent,
      };
    }
    return {
      phase: 'transcribing',
      label: 'Розпізнавання…',
      stepDetail: stepDetail || 'Усе гаразд, процес триває',
      percent: null,
    };
  }

  return { phase: 'idle', label: '', stepDetail: '', percent: null };
}

/**
 * Returns true when the Settings drawer icon should display a subtle attention dot.
 */
export function shouldHighlightSettings({
  cacheAccessible = true,
  showCertGuide = false,
} = {}) {
  return Boolean(cacheAccessible === false || showCertGuide);
}

/**
 * Extracts a compact, unobtrusive tail snippet of the latest transcribed text
 * for the borderless faded preview at the bottom of the waiting screen.
 */
export function extractPartialPreviewSnippet(text = '', maxChars = 190) {
  const normalized = String(text ?? '').replace(/\s+/g, ' ').trim();
  if (!normalized) return '';
  if (normalized.length <= maxChars) return normalized;

  const rawTail = normalized.slice(-maxChars);
  const firstSpace = rawTail.indexOf(' ');
  const cleanTail = firstSpace > 0 && firstSpace < maxChars * 0.45
    ? rawTail.slice(firstSpace + 1).trimStart()
    : rawTail.trimStart();

  return `…${cleanTail || rawTail.trimStart()}`;
}

/**
 * Resolves what should be preserved when the user stops an in-progress file transcription.
 * Always keeps already-transcribed partial segments instead of discarding completed work.
 */
export function resolveStopTranscriptionOutcome({
  partialText = '',
  partialSegments = [],
} = {}) {
  const cleanText = String(partialText ?? '').trim();
  const cleanSegments = Array.isArray(partialSegments)
    ? partialSegments.filter((seg) => seg && String(seg.text ?? '').trim())
    : [];

  if (cleanText) {
    return {
      hasPartial: true,
      text: cleanText,
      segments: cleanSegments,
      notice: 'Зупинено · збережено розпізнану частину.',
    };
  }

  return {
    hasPartial: false,
    text: '',
    segments: [],
    notice: 'Обробку зупинено.',
  };
}
