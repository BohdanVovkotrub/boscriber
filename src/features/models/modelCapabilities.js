/**
 * Capability matrix for BoScriber models, compute engines (incl. MWEX),
 * analysis depth, pause detection (VAD), language filtering, and source actions.
 *
 * Single source of truth so Settings and Home controls strictly reflect
 * what actually works on the user's device and chosen model.
 */

export const APPLE_SYSTEM_MODEL_ID = 'apple-system-speech';
export const APPLE_SYSTEM_MODEL_LABEL = 'Системний Apple (iOS/macOS)';
export const MWEX_ENGINE_NAME = 'MWEX';

export function isAppleSystemModelId(modelId) {
  return modelId === APPLE_SYSTEM_MODEL_ID;
}

/**
 * Resolves exact active/disabled capability matrix for (model x platform x device).
 */
export function resolveModelCapabilities({
  model = null,
  modelId = '',
  platform = 'desktop',
  webgpuAvailable = false,
  systemSpeechSupported = false,
  devicePreference = 'auto',
} = {}) {
  const effectiveId = modelId || model?.id || '';
  const isAppleSystem = isAppleSystemModelId(effectiveId);
  const isMobile = platform !== 'desktop';
  const hasWgpuProfile = Boolean(
    model?.wgpuProfile &&
    Array.isArray(model.wgpuProfile.platforms) &&
    model.wgpuProfile.platforms.includes(platform),
  );
  const hasSplitMobile = Boolean(
    model?.splitMobileProfile &&
    Array.isArray(model.splitMobileProfile.platforms) &&
    model.splitMobileProfile.platforms.includes(platform),
  );
  const mobileOnnxSupported = !isMobile || model?.recommendedDevice === 'mobile';
  const desktopOnlyOnMobile = Boolean(
    isMobile && !isAppleSystem && !hasWgpuProfile && model?.recommendedDevice === 'desktop',
  );

  const mwexEnabled = !isAppleSystem && hasWgpuProfile && Boolean(webgpuAvailable);
  const onnxGpuEnabled = !isAppleSystem && Boolean(webgpuAvailable) && (
    !isMobile || (model?.recommendedDevice === 'mobile' && !hasWgpuProfile) || hasSplitMobile
  );
  const onnxCpuEnabled = !isAppleSystem && (
    !isMobile || (model?.recommendedDevice === 'mobile' && !hasWgpuProfile)
  );
  const systemAppleEnabled = isAppleSystem && Boolean(systemSpeechSupported);

  const computeOptions = [
    {
      id: 'auto',
      label: 'Авто',
      enabled: mwexEnabled || onnxGpuEnabled || onnxCpuEnabled || systemAppleEnabled,
    },
    {
      id: 'mwex-gpu',
      label: `${MWEX_ENGINE_NAME} (GPU)`,
      enabled: mwexEnabled,
    },
    {
      id: 'webgpu',
      label: 'GPU (ONNX)',
      enabled: onnxGpuEnabled,
    },
    {
      id: 'wasm',
      label: 'CPU (ONNX)',
      enabled: onnxCpuEnabled,
    },
    {
      id: 'system-apple',
      label: 'Системний Apple',
      enabled: systemAppleEnabled,
    },
  ];

  // Resolve effective concrete compute backend from user preference + enabled options
  let effectiveCompute = 'wasm';
  if (isAppleSystem) {
    effectiveCompute = systemAppleEnabled ? 'system-apple' : 'unavailable';
  } else if (devicePreference === 'mwex-gpu' && mwexEnabled) {
    effectiveCompute = 'mwex-gpu';
  } else if (devicePreference === 'webgpu' && onnxGpuEnabled) {
    effectiveCompute = 'webgpu';
  } else if (devicePreference === 'wasm' && onnxCpuEnabled) {
    effectiveCompute = 'wasm';
  } else {
    // 'auto' or preference unavailable for this model/platform
    if (isMobile && mwexEnabled) {
      effectiveCompute = 'mwex-gpu';
    } else if (onnxGpuEnabled && (!isMobile || hasSplitMobile)) {
      effectiveCompute = 'webgpu';
    } else if (onnxCpuEnabled) {
      effectiveCompute = 'wasm';
    } else if (mwexEnabled) {
      effectiveCompute = 'mwex-gpu';
    } else if (onnxGpuEnabled) {
      effectiveCompute = 'webgpu';
    } else {
      effectiveCompute = 'unavailable';
    }
  }

  const isMwexActive = effectiveCompute === 'mwex-gpu';
  const isOnnxActive = effectiveCompute === 'webgpu' || effectiveCompute === 'wasm';

  const supportsFile = !isAppleSystem && effectiveCompute !== 'unavailable';
  const supportsLive = isAppleSystem
    ? Boolean(systemSpeechSupported)
    : isOnnxActive;
  const supportsAutoLanguage = !isAppleSystem;
  const supportedLanguageIds = Array.isArray(model?.supportedLanguages) && model.supportedLanguages.length > 0
    ? model.supportedLanguages
    : null;

  const analysisDepthOptions = [
    {
      id: 'standard',
      label: 'Один прохід',
      enabled: isMwexActive || isOnnxActive,
    },
    {
      id: 'accurate',
      label: 'Кілька варіантів (Beam Search)',
      enabled: isOnnxActive,
    },
  ];

  const vadOptions = [
    {
      id: 'auto',
      label: 'Авто',
      enabled: isMwexActive || isOnnxActive,
    },
    {
      id: 'energy',
      label: 'Легкий (Zero-WASM)',
      enabled: isMwexActive || isOnnxActive,
    },
    {
      id: 'silero',
      label: 'Нейромережа (Silero)',
      enabled: isOnnxActive,
    },
    {
      id: 'system-apple',
      label: 'Системний Apple',
      enabled: systemAppleEnabled,
    },
  ];

  return {
    isAppleSystem,
    desktopOnlyOnMobile,
    mobileOnnxSupported,
    computeOptions,
    effectiveCompute,
    isMwexActive,
    isOnnxActive,
    supportsFile,
    supportsLive,
    supportsAutoLanguage,
    supportedLanguageIds,
    analysisDepthOptions,
    vadOptions,
  };
}

/**
 * Formats a clean, non-scary model option label (no "важка"!).
 * Shows App Store style download indicator (↓) for uncached models and ✓ for cached ones.
 */
export function formatModelListOptionLabel({
  label = '',
  cached = false,
  desktopOnly = false,
  isAppleSystem = false,
  systemSpeechSupported = false,
} = {}) {
  const shortName = label ? label.split(' · ')[0].trim() : 'Модель';
  if (isAppleSystem) {
    return systemSpeechSupported ? `✓ ${shortName}` : `${shortName} · лише Apple`;
  }
  const prefix = cached ? '✓ ' : '↓ ';
  const suffix = desktopOnly ? ' · для ПК' : '';
  return `${prefix}${shortName}${suffix}`;
}

/**
 * Filters available recognition languages according to the active model's capabilities.
 */
export function filterLanguagesForModel(languages = [], capabilities = null) {
  if (!Array.isArray(languages)) return [];
  return languages.filter((lang) => {
    if (!lang?.id) return false;
    if (lang.id === 'auto' && capabilities && !capabilities.supportsAutoLanguage) {
      return false;
    }
    if (capabilities?.supportedLanguageIds && lang.id !== 'auto') {
      return capabilities.supportedLanguageIds.includes(lang.id);
    }
    return true;
  });
}
