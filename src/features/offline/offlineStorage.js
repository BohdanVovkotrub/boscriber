import { emptyAndDeleteCache, TRANSFORMERS_CACHE_NAME } from '../models/modelCache.js';
import { resolveSplitModelProfile } from '../transcription/splitWhisperPlan.js';

export const PENDING_MODEL_DOWNLOAD_KEY = 'whisper-web:pending-model-download';

/** Records an in-flight model download so an OS tab crash (e.g. iOS Jetsam) can be cleaned up on reload. */
export function markModelDownloadPending(
  { modelId, repository, label } = {},
  storage = globalThis.localStorage,
) {
  if (!modelId || !repository || !storage || typeof storage.setItem !== 'function') {
    return false;
  }
  try {
    storage.setItem(
      PENDING_MODEL_DOWNLOAD_KEY,
      JSON.stringify({
        modelId,
        repository,
        label: label ?? modelId,
        startedAt: Date.now(),
      }),
    );
    return true;
  } catch {
    return false;
  }
}

/** Clears the in-flight model download marker after completion or handled failure. */
export function clearPendingModelDownload(storage = globalThis.localStorage) {
  if (!storage || typeof storage.removeItem !== 'function') return;
  try {
    storage.removeItem(PENDING_MODEL_DOWNLOAD_KEY);
  } catch {
    // Ignore storage access errors.
  }
}

/** Reads and removes any interrupted model download marker from the previous session. */
export function consumePendingModelDownload(storage = globalThis.localStorage) {
  if (!storage || typeof storage.getItem !== 'function') return null;
  let raw = null;
  try {
    raw = storage.getItem(PENDING_MODEL_DOWNLOAD_KEY);
  } catch {
    return null;
  }
  clearPendingModelDownload(storage);
  if (!raw) return null;
  try {
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed.modelId === 'string' && typeof parsed.repository === 'string') {
      return {
        modelId: parsed.modelId,
        repository: parsed.repository,
        label: typeof parsed.label === 'string' ? parsed.label : parsed.modelId,
        startedAt: Number.isFinite(parsed.startedAt) ? Number(parsed.startedAt) : null,
      };
    }
  } catch {
    // Ignore malformed marker.
  }
  return null;
}

/** Formats byte counts into compact Ukrainian units (Б / КБ / МБ / ГБ). */
export function formatStorageBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes < 1024) return `${Math.round(bytes)} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} МБ`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} ГБ`;
}

/** Detects whether the web app is running as an installed standalone PWA. */
export function isStandalonePwa(win = globalThis.window) {
  if (!win || typeof win !== 'object') return false;
  const mediaMatch = typeof win.matchMedia === 'function' && win.matchMedia('(display-mode: standalone)').matches;
  const iosStandalone = Boolean(win.navigator && 'standalone' in win.navigator && win.navigator.standalone);
  return Boolean(mediaMatch || iosStandalone);
}

/** Classifies Service Worker registration errors, highlighting self-signed HTTPS blocks. */
export function classifyServiceWorkerError(error) {
  const name = error && typeof error === 'object' && 'name' in error ? String(error.name) : '';
  const message = error instanceof Error ? error.message : String(error ?? '');
  if (
    name === 'SecurityError' ||
    /(ssl|certificate|secure|insecure|tls|trust)/i.test(message)
  ) {
    return {
      status: 'ssl-blocked',
      message: 'Офлайн-оболонка недоступна через недовірений самопідписаний HTTPS-сертифікат (для офлайн-запуску по LAN потрібен довірений rootCA або публічний HTTPS).',
    };
  }
  return {
    status: 'error',
    message: message || 'Не вдалося зареєструвати Service Worker для офлайн-режиму.',
  };
}

/** Registers the Service Worker and reports current offline-shell readiness cleanly. */
export async function registerOfflineServiceWorker({
  nav = globalThis.navigator,
  isSecureContext = typeof globalThis.isSecureContext === 'boolean' ? globalThis.isSecureContext : false,
  protocol = globalThis.location?.protocol ?? '',
  scriptUrl = '/sw.js',
} = {}) {
  if (!nav || !('serviceWorker' in nav) || !nav.serviceWorker?.register) {
    if (protocol === 'https:') {
      return {
        status: 'ssl-blocked',
        message: 'Браузер приховав Service Worker на HTTPS (типово для iOS Safari з недовіреним самопідписаним сертифікатом). Встановіть і додайте до довірених rootCA.crt.',
        registration: null,
      };
    }
    return {
      status: 'unsupported',
      message: 'Service Worker недоступний у цьому браузері або поза HTTPS.',
      registration: null,
    };
  }
  if (!isSecureContext) {
    return {
      status: 'unsupported',
      message: 'Service Worker недоступний поза захищеним контекстом (HTTPS або localhost).',
      registration: null,
    };
  }

  try {
    const script = new URL(scriptUrl, globalThis.location?.href ?? 'https://localhost/');
    const registration = await nav.serviceWorker.register(scriptUrl, {
      scope: new URL('.', script).pathname,
      updateViaCache: 'none',
    });
    const isReady = Boolean(registration.active);
    return {
      status: isReady ? 'ready' : 'installing',
      message: isReady
        ? 'Офлайн-оболонка активна: застосунок зможе відкриватися без мережі.'
        : 'Офлайн-оболонка встановлюється та кешує файли застосунку…',
      registration,
    };
  } catch (error) {
    return {
      ...classifyServiceWorkerError(error),
      registration: null,
    };
  }
}

/** Queries browser storage usage, quota, persistence, and standalone PWA state. */
export async function getStorageSummary({
  storage = globalThis.navigator?.storage,
  win = globalThis.window,
} = {}) {
  const isStandalone = isStandalonePwa(win);
  if (!storage || typeof storage.estimate !== 'function') {
    return {
      supported: false,
      usageBytes: null,
      quotaBytes: null,
      usageLabel: '—',
      quotaLabel: '—',
      persisted: null,
      isStandalone,
    };
  }

  let usageBytes = null;
  let quotaBytes = null;
  try {
    const estimate = await storage.estimate();
    if (Number.isFinite(estimate?.usage)) usageBytes = Number(estimate.usage);
    if (Number.isFinite(estimate?.quota)) quotaBytes = Number(estimate.quota);
  } catch {
    // Ignore estimate errors in restricted contexts.
  }

  let persisted = null;
  if (typeof storage.persisted === 'function') {
    try {
      persisted = Boolean(await storage.persisted());
    } catch {
      persisted = null;
    }
  }

  return {
    supported: true,
    usageBytes,
    quotaBytes,
    usageLabel: usageBytes !== null ? formatStorageBytes(usageBytes) : '—',
    quotaLabel: quotaBytes !== null ? formatStorageBytes(quotaBytes) : '—',
    persisted,
    isStandalone,
  };
}

/** Requests persistent browser storage so OS/browser is less likely to evict cached models. */
export async function requestPersistentStorage(storage = globalThis.navigator?.storage) {
  if (!storage || typeof storage.persist !== 'function') return false;
  try {
    if (typeof storage.persisted === 'function' && await storage.persisted()) {
      return true;
    }
    return Boolean(await storage.persist());
  } catch {
    return false;
  }
}

const REQUIRED_SHELL_OFFLINE_ASSETS = [
  '/config/app.config.json',
  '/config/models.json',
  '/vendor/vad/silero_vad_legacy.onnx',
  '/vendor/vad/vad.worklet.bundle.min.js',
];

function urlMatchesArtifactPath(url, artifactPath) {
  const clean = String(artifactPath ?? '').replace(/^\/+/, '');
  if (!clean) return false;
  return url.includes(`/${clean}`) && (url.endsWith(`/${clean}`) || url.includes(`/${clean}?`));
}

function hasRequiredModelRuntimeAssets(modelUrls, splitProfile = null) {
  const hasEncoder = splitProfile
    ? modelUrls.some((url) => urlMatchesArtifactPath(url, splitProfile.encoderArtifact))
    : modelUrls.some((url) => /encoder_model.*\.onnx/i.test(url));
  const hasDecoder = splitProfile
    ? modelUrls.some((url) => urlMatchesArtifactPath(url, splitProfile.decoderArtifact))
    : modelUrls.some((url) => /decoder_model_merged.*\.onnx/i.test(url));
  const hasConfig = modelUrls.some((url) => /\/config\.json(\?|$)/i.test(url));
  const hasTokenizer = modelUrls.some((url) => /\/tokenizer(_config)?\.json(\?|$)/i.test(url));
  const hasPreprocessor = modelUrls.some((url) => /\/preprocessor_config\.json(\?|$)/i.test(url));
  const hasGenerationConfig = splitProfile
    ? modelUrls.some((url) => /\/generation_config\.json(\?|$)/i.test(url))
    : true;
  return hasEncoder && hasDecoder && hasConfig && hasTokenizer && hasPreprocessor && hasGenerationConfig;
}

/** Checks OPFS whisper-wgpu-weights directory for cached MWEX model encoder files. */
async function inspectWgpuOpfsCachedModelIds(models, storage = globalThis.navigator?.storage) {
  const found = [];
  if (!storage || typeof storage.getDirectory !== 'function' || !Array.isArray(models)) {
    return found;
  }
  const wgpuModels = models.filter((m) => m?.id && m?.wgpuProfile?.modelId);
  if (wgpuModels.length === 0) return found;
  try {
    const root = await storage.getDirectory();
    const dir = await root.getDirectoryHandle('whisper-wgpu-weights', { create: false });
    for (const model of wgpuModels) {
      const fileName = `${model.wgpuProfile.modelId}_enc_q8_0.wgpu.bin`;
      try {
        const fh = await dir.getFileHandle(fileName, { create: false });
        const file = await fh.getFile();
        const expectedMin = model.wgpuProfile.encoderBytes ?? 1024 * 1024;
        if (file.size >= expectedMin) {
          found.push(model.id);
        }
      } catch {
        // Not cached in OPFS
      }
    }
  } catch {
    // OPFS directory does not exist yet
  }
  return found;
}

/**
 * Inspects Transformers.js Cache Storage (`transformers-cache`) and shell caches to verify
 * whether browser caching is working, which models have weights cached, and which models
 * plus shell assets are genuinely complete for full offline execution.
 */
export async function inspectModelCache(
  models = [],
  cacheStorage = globalThis.caches,
  options = {},
) {
  if (!cacheStorage || typeof cacheStorage.open !== 'function') {
    return {
      accessible: false,
      cachedModelIds: [],
      offlineReadyModelIds: [],
      shellAssetsReady: false,
      entryCount: 0,
      totalCacheEntries: 0,
      errorMessage: 'Cache Storage недоступний у цьому браузері — завантажені моделі не зберігатимуться після оновлення сторінки.',
    };
  }

  try {
    let totalCacheEntries = 0;
    let hasTransformersCache = true;
    let shellAssetsReady = false;

    if (typeof cacheStorage.keys === 'function') {
      const cacheNames = await cacheStorage.keys();
      hasTransformersCache = cacheNames.includes(TRANSFORMERS_CACHE_NAME);
      const shellUrls = new Set();

      for (const name of cacheNames) {
        try {
          const bucket = await cacheStorage.open(name);
          const keys = await bucket.keys();
          totalCacheEntries += keys.length;
          if (name.startsWith('whisper-web-shell-')) {
            for (const req of keys) {
              const rawUrl = typeof req === 'string' ? req : String(req?.url ?? '');
              try {
                shellUrls.add(new URL(rawUrl, 'https://local.invalid').pathname);
              } catch {
                shellUrls.add(rawUrl);
              }
            }
          }
        } catch {
          // Ignore individual cache bucket read errors.
        }
      }

      shellAssetsReady = REQUIRED_SHELL_OFFLINE_ASSETS.every((asset) =>
        Array.from(shellUrls).some((url) => url.endsWith(asset)),
      );
    } else if (typeof cacheStorage.has === 'function') {
      hasTransformersCache = await cacheStorage.has(TRANSFORMERS_CACHE_NAME);
    }

    if (!hasTransformersCache) {
      const opfsCachedIds = await inspectWgpuOpfsCachedModelIds(models);
      return {
        accessible: true,
        cachedModelIds: opfsCachedIds,
        offlineReadyModelIds: opfsCachedIds,
        shellAssetsReady,
        entryCount: opfsCachedIds.length,
        totalCacheEntries,
        errorMessage: null,
      };
    }

    const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
    const requests = await cache.keys();
    const urls = requests.map((req) => (typeof req === 'string' ? req : String(req?.url ?? '')));
    if (typeof cacheStorage.keys !== 'function') {
      totalCacheEntries = urls.length;
    }

    const cachedModelIds = [];
    const offlineReadyModelIds = [];
    const inspectPlatform = options?.platform;
    const inspectDevicePref = options?.devicePreference ?? 'auto';
    const inspectWebGpuAvailable = options?.webgpuAvailable ?? true;
    for (const model of models) {
      if (!model?.id || !model?.repository) continue;
      const repoMarker = `/${model.repository}/`;
      const modelUrls = urls.filter((url) => url.includes(repoMarker));
      const splitProfile = inspectPlatform
        ? resolveSplitModelProfile(model, {
            platform: inspectPlatform,
            devicePreference: inspectDevicePref,
            webgpuAvailable: inspectWebGpuAvailable,
          })
        : null;
      const hasEncoder = splitProfile
        ? modelUrls.some((url) => urlMatchesArtifactPath(url, splitProfile.encoderArtifact))
        : modelUrls.some((url) => /encoder_model.*\.onnx/i.test(url));
      const hasDecoder = splitProfile
        ? modelUrls.some((url) => urlMatchesArtifactPath(url, splitProfile.decoderArtifact))
        : modelUrls.some((url) => /decoder_model_merged.*\.onnx/i.test(url));
      if (hasEncoder && hasDecoder) {
        cachedModelIds.push(model.id);
      }
      if (hasRequiredModelRuntimeAssets(modelUrls, splitProfile)) {
        offlineReadyModelIds.push(model.id);
      }
    }

    const opfsCachedIds = await inspectWgpuOpfsCachedModelIds(models);
    for (const id of opfsCachedIds) {
      if (!cachedModelIds.includes(id)) cachedModelIds.push(id);
      if (!offlineReadyModelIds.includes(id)) offlineReadyModelIds.push(id);
    }

    return {
      accessible: true,
      cachedModelIds,
      offlineReadyModelIds,
      shellAssetsReady,
      entryCount: urls.length + opfsCachedIds.length,
      totalCacheEntries,
      errorMessage: null,
    };
  } catch {
    return {
      accessible: false,
      cachedModelIds: [],
      offlineReadyModelIds: [],
      shellAssetsReady: false,
      entryCount: 0,
      totalCacheEntries: 0,
      errorMessage: 'Браузер заблокував Cache Storage (часто на iOS Safari при недовіреному самопідписаному HTTPS або в приватному режимі) — моделі не зберігаються на пристрої.',
    };
  }
}

/** Computes consistent UI availability state for the selected model. */
export function getModelAvailabilityState({
  modelReady = false,
  selectedModelCached = false,
  cacheAccessible = true,
  inferenceDevice = null,
} = {}) {
  const isAvailable = Boolean(modelReady || selectedModelCached);
  const showDownloadButton = !isAvailable;
  const deviceLabel = inferenceDevice === 'webgpu' ? 'WebGPU-профіль' : inferenceDevice === 'wasm' ? 'WASM/CPU' : '';

  if (modelReady) {
    return {
      isAvailable: true,
      showDownloadButton: false,
      statusText: `Модель завантажена${deviceLabel ? ` · ${deviceLabel}` : ''}`,
    };
  }

  if (selectedModelCached) {
    return {
      isAvailable: true,
      showDownloadButton: false,
      statusText: 'Модель завантажена (у кеші пристрою · відкриється автоматично)',
    };
  }

  if (cacheAccessible === false) {
    return {
      isAvailable: false,
      showDownloadButton: true,
      statusText: 'Кеш моделей заблоковано браузером (потрібен довірений HTTPS)',
    };
  }

  return {
    isAvailable: false,
    showDownloadButton: true,
    statusText: 'Модель ще не завантажена на цей пристрій',
  };
}

/**
 * Full "clean slate" reset: deletes all Cache Storage entries (entry-by-entry + cache buckets),
 * clears OPFS (Origin Private File System), unregisters all Service Workers, clears Web Storage,
 * and removes IndexedDB databases.
 */
export async function resetAllOfflineStorage({
  cacheStorage = globalThis.caches,
  serviceWorkerContainer = globalThis.navigator?.serviceWorker,
  localStorageRef = globalThis.localStorage,
  sessionStorageRef = globalThis.sessionStorage,
  indexedDbRef = globalThis.indexedDB,
  storageManager = globalThis.navigator?.storage,
} = {}) {
  const deletedCaches = [];
  let deletedEntries = 0;
  if (cacheStorage && typeof cacheStorage.keys === 'function' && typeof cacheStorage.delete === 'function') {
    const keys = await cacheStorage.keys();
    for (const key of keys) {
      const result = await emptyAndDeleteCache(cacheStorage, key);
      deletedEntries += result.deletedEntries;
      if (result.deleted) {
        deletedCaches.push(key);
      }
    }
  }

  let deletedOpfsEntries = 0;
  if (storageManager && typeof storageManager.getDirectory === 'function') {
    try {
      const rootDir = await storageManager.getDirectory();
      if (rootDir && typeof rootDir.removeEntry === 'function') {
        const entryNames = [];
        if (typeof rootDir.keys === 'function') {
          for await (const name of rootDir.keys()) {
            entryNames.push(name);
          }
        } else if (typeof rootDir.entries === 'function') {
          for await (const [name] of rootDir.entries()) {
            entryNames.push(name);
          }
        }
        for (const name of entryNames) {
          try {
            await rootDir.removeEntry(name, { recursive: true });
            deletedOpfsEntries += 1;
          } catch {
            // Continue removing remaining OPFS entries.
          }
        }
      }
    } catch {
      // Ignore OPFS errors in browsers where OPFS is unavailable or restricted.
    }
  }

  let unregisteredWorkers = 0;
  if (serviceWorkerContainer && typeof serviceWorkerContainer.getRegistrations === 'function') {
    try {
      const registrations = await serviceWorkerContainer.getRegistrations();
      for (const registration of registrations) {
        if (await registration.unregister()) {
          unregisteredWorkers += 1;
        }
      }
    } catch {
      // Ignore SW unregistration errors.
    }
  }

  try {
    localStorageRef?.clear?.();
  } catch {
    // Ignore restricted storage errors.
  }
  try {
    sessionStorageRef?.clear?.();
  } catch {
    // Ignore restricted storage errors.
  }

  const clearedDatabases = [];
  if (indexedDbRef && typeof indexedDbRef.databases === 'function' && typeof indexedDbRef.deleteDatabase === 'function') {
    try {
      const databases = await indexedDbRef.databases();
      for (const db of databases) {
        if (!db?.name) continue;
        await new Promise((resolve) => {
          const request = indexedDbRef.deleteDatabase(db.name);
          request.onsuccess = () => resolve(true);
          request.onerror = () => resolve(false);
          request.onblocked = () => resolve(false);
        });
        clearedDatabases.push(db.name);
      }
    } catch {
      // Ignore IndexedDB cleanup errors.
    }
  }

  return {
    deletedCaches,
    deletedEntries,
    deletedOpfsEntries,
    unregisteredWorkers,
    clearedDatabases,
  };
}
