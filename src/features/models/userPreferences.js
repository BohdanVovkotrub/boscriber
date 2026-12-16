export const USER_PREFERENCES_STORAGE_KEY = 'whisper-web:user-preferences';

const LOW_ACCURACY_MODEL_IDS = new Set([
  'whisper-tiny-multilingual',
  'whisper-base-multilingual',
]);

/** Reads saved user preferences (last chosen model, language, engine, Live VAD) from localStorage. */
export function loadUserPreferences(storage = globalThis.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') return {};
  try {
    const raw = storage.getItem(USER_PREFERENCES_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object') return {};
    return {
      modelId: typeof parsed.modelId === 'string' ? parsed.modelId : undefined,
      languageId: typeof parsed.languageId === 'string' ? parsed.languageId : undefined,
      devicePreference: typeof parsed.devicePreference === 'string' ? parsed.devicePreference : undefined,
      liveVadPreference: typeof parsed.liveVadPreference === 'string' ? parsed.liveVadPreference : undefined,
      decodingQuality:
        parsed.decodingQuality === 'accurate' || parsed.decodingQuality === 'standard'
          ? parsed.decodingQuality
          : undefined,
      liveEngine:
        parsed.liveEngine === 'system' || parsed.liveEngine === 'whisper'
          ? parsed.liveEngine
          : undefined,
      systemSpeechNoticeAccepted:
        typeof parsed.systemSpeechNoticeAccepted === 'boolean'
          ? parsed.systemSpeechNoticeAccepted
          : undefined,
    };
  } catch {
    return {};
  }
}

/** Persists partial user preference updates into localStorage safely. */
export function saveUserPreferences(partial = {}, storage = globalThis.localStorage) {
  if (!storage || typeof storage.setItem !== 'function') return false;
  try {
    const current = loadUserPreferences(storage);
    const next = { ...current, ...partial };
    storage.setItem(USER_PREFERENCES_STORAGE_KEY, JSON.stringify(next));
    return true;
  } catch {
    return false;
  }
}

/**
 * Resolves the initial model ID:
 * 1) User's last chosen model (if still present in the catalog)
 * 2) Desktop with WebGPU -> Large-v3 Turbo
 * 3) Mobile / non-WebGPU -> Small
 * 4) Fallback -> catalog defaultModelId
 */
export function resolveInitialModelId({
  savedModelId,
  catalogModels = [],
  defaultModelId = '',
  deviceProfile = null,
} = {}) {
  const validIds = new Set(catalogModels.map((model) => model?.id).filter(Boolean));

  if (savedModelId && validIds.has(savedModelId)) {
    return savedModelId;
  }

  const isDesktopWebGpu =
    deviceProfile?.platform === 'desktop' &&
    Boolean(deviceProfile?.webgpuAvailable || deviceProfile?.availableDevicePreferences?.includes('webgpu'));

  if (isDesktopWebGpu && validIds.has('whisper-large-v3-turbo')) {
    return 'whisper-large-v3-turbo';
  }

  if (validIds.has('whisper-small-multilingual')) {
    return 'whisper-small-multilingual';
  }

  return defaultModelId;
}

/** Returns true for lightweight models where users may want a hint to try a larger model. */
export function isLowAccuracyModel(modelId) {
  return LOW_ACCURACY_MODEL_IDS.has(String(modelId ?? ''));
}

/** Resolves Whisper beam width from the user-facing decoding quality preference. */
export function resolveNumBeams(decodingQuality) {
  return decodingQuality === 'accurate' ? 3 : 1;
}
