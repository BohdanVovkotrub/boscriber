import assert from 'node:assert/strict';
import test from 'node:test';
import {
  classifyServiceWorkerError,
  clearPendingModelDownload,
  consumePendingModelDownload,
  formatStorageBytes,
  getModelAvailabilityState,
  getStorageSummary,
  inspectModelCache,
  markModelDownloadPending,
  registerOfflineServiceWorker,
  requestPersistentStorage,
  resetAllOfflineStorage,
} from '../src/features/offline/offlineStorage.js';

test('formats storage byte sizes cleanly across units', () => {
  assert.equal(formatStorageBytes(512), '512 Б');
  assert.equal(formatStorageBytes(1536), '1.5 КБ');
  assert.equal(formatStorageBytes(250 * 1024 * 1024), '250.0 МБ');
  assert.equal(formatStorageBytes(1.5 * 1024 * 1024 * 1024), '1.50 ГБ');
  assert.equal(formatStorageBytes(-1), '—');
});

test('classifies self-signed SSL Service Worker errors separately from generic failures', () => {
  assert.equal(
    classifyServiceWorkerError(new Error('An SSL certificate error occurred when fetching the script.')).status,
    'ssl-blocked',
  );
  assert.equal(classifyServiceWorkerError({ name: 'SecurityError', message: 'blocked' }).status, 'ssl-blocked');
  assert.equal(classifyServiceWorkerError(new Error('Network timeout')).status, 'error');
});

test('registers Service Worker and treats missing serviceWorker on HTTPS (iOS Safari untrusted cert) as ssl-blocked', async () => {
  const unsupportedHttp = await registerOfflineServiceWorker({ nav: {}, isSecureContext: false, protocol: 'http:' });
  assert.equal(unsupportedHttp.status, 'unsupported');

  const hiddenOnHttps = await registerOfflineServiceWorker({ nav: {}, isSecureContext: true, protocol: 'https:' });
  assert.equal(hiddenOnHttps.status, 'ssl-blocked');

  const ready = await registerOfflineServiceWorker({
    nav: {
      serviceWorker: {
        register: async () => ({ active: {} }),
      },
    },
    isSecureContext: true,
  });
  assert.equal(ready.status, 'ready');

  let registrationOptions;
  const pagesReady = await registerOfflineServiceWorker({
    nav: {
      serviceWorker: {
        register: async (_scriptUrl, options) => {
          registrationOptions = options;
          return { active: {} };
        },
      },
    },
    isSecureContext: true,
    scriptUrl: '/boscriber/sw.js',
  });
  assert.equal(pagesReady.status, 'ready');
  assert.equal(registrationOptions.scope, '/boscriber/');

  const sslBlocked = await registerOfflineServiceWorker({
    nav: {
      serviceWorker: {
        register: async () => {
          throw new Error('SSL certificate error');
        },
      },
    },
    isSecureContext: true,
  });
  assert.equal(sslBlocked.status, 'ssl-blocked');
});

test('reports storage quota summary and requests persistent storage safely', async () => {
  let persistCalled = false;
  const storage = {
    estimate: async () => ({ usage: 100 * 1024 * 1024, quota: 2 * 1024 * 1024 * 1024 }),
    persisted: async () => false,
    persist: async () => {
      persistCalled = true;
      return true;
    },
  };

  const summary = await getStorageSummary({ storage, win: null });
  assert.equal(summary.supported, true);
  assert.equal(summary.usageLabel, '100.0 МБ');
  assert.equal(summary.quotaLabel, '2.00 ГБ');
  assert.equal(summary.persisted, false);

  assert.equal(await requestPersistentStorage(storage), true);
  assert.equal(persistCalled, true);
});

test('resets all caches entry-by-entry, clears OPFS, unregisters Service Workers, and clears Web Storage and IndexedDB', async () => {
  const cacheEntries = new Map([
    ['transformers-cache', new Set(['https://huggingface.co/a', 'https://huggingface.co/b'])],
    ['whisper-web-shell-abc123', new Set(['https://localhost:8443/'])],
  ]);
  const opfsRemoved = [];
  let unregistered = 0;
  let localCleared = false;
  let sessionCleared = false;
  const deletedDbs = [];

  const result = await resetAllOfflineStorage({
    cacheStorage: {
      keys: async () => Array.from(cacheEntries.keys()),
      open: async (key) => {
        const set = cacheEntries.get(key);
        return {
          keys: async () => Array.from(set).map((url) => ({ url })),
          delete: async (req) => set.delete(req.url),
        };
      },
      delete: async (key) => cacheEntries.delete(key),
    },
    storageManager: {
      getDirectory: async () => ({
        async *keys() {
          yield 'partial-download.tmp';
          yield 'onnx-cache';
        },
        removeEntry: async (name, options) => {
          opfsRemoved.push({ name, recursive: options?.recursive });
        },
      }),
    },
    serviceWorkerContainer: {
      getRegistrations: async () => [
        { unregister: async () => { unregistered += 1; return true; } },
      ],
    },
    localStorageRef: { clear: () => { localCleared = true; } },
    sessionStorageRef: { clear: () => { sessionCleared = true; } },
    indexedDbRef: {
      databases: async () => [{ name: 'test-db' }],
      deleteDatabase: (name) => {
        deletedDbs.push(name);
        const req = {};
        queueMicrotask(() => req.onsuccess?.());
        return req;
      },
    },
  });

  assert.deepEqual(result.deletedCaches, ['transformers-cache', 'whisper-web-shell-abc123']);
  assert.equal(result.deletedEntries, 3);
  assert.equal(result.deletedOpfsEntries, 2);
  assert.deepEqual(opfsRemoved, [
    { name: 'partial-download.tmp', recursive: true },
    { name: 'onnx-cache', recursive: true },
  ]);
  assert.equal(cacheEntries.size, 0);
  assert.equal(result.unregisteredWorkers, 1);
  assert.equal(unregistered, 1);
  assert.equal(localCleared, true);
  assert.equal(sessionCleared, true);
  assert.deepEqual(result.clearedDatabases, ['test-db']);
  assert.deepEqual(deletedDbs, ['test-db']);
});

test('tracks and consumes pending model download journal for crash recovery', () => {
  const store = new Map();
  const fakeStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };

  assert.equal(
    markModelDownloadPending(
      { modelId: 'whisper-medium-multilingual', repository: 'onnx-community/whisper-medium', label: 'Medium · 769M' },
      fakeStorage,
    ),
    true,
  );
  const consumed = consumePendingModelDownload(fakeStorage);
  assert.equal(consumed?.modelId, 'whisper-medium-multilingual');
  assert.equal(consumed?.repository, 'onnx-community/whisper-medium');
  assert.equal(consumed?.label, 'Medium · 769M');
  assert.equal(consumePendingModelDownload(fakeStorage), null);

  markModelDownloadPending(
    { modelId: 'whisper-small-multilingual', repository: 'onnx-community/whisper-small' },
    fakeStorage,
  );
  clearPendingModelDownload(fakeStorage);
  assert.equal(consumePendingModelDownload(fakeStorage), null);
});

test('inspects transformers-cache to identify fully cached models and detects blocked CacheStorage', async () => {
  const models = [
    { id: 'whisper-tiny-multilingual', repository: 'onnx-community/whisper-tiny' },
    { id: 'whisper-small-multilingual', repository: 'onnx-community/whisper-small' },
  ];

  const fakeCacheStorage = {
    open: async (name) => {
      assert.equal(name, 'transformers-cache');
      return {
        keys: async () => [
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/onnx/encoder_model_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/onnx/decoder_model_merged_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx' },
        ],
      };
    },
  };

  const inspection = await inspectModelCache(models, fakeCacheStorage);
  assert.equal(inspection.accessible, true);
  assert.deepEqual(inspection.cachedModelIds, ['whisper-tiny-multilingual']);
  assert.equal(inspection.entryCount, 3);

  const emptyWithoutCreating = await inspectModelCache(models, {
    has: async () => false,
    open: async () => {
      throw new Error('should not open non-existent cache');
    },
  });
  assert.equal(emptyWithoutCreating.accessible, true);
  assert.deepEqual(emptyWithoutCreating.cachedModelIds, []);
  assert.equal(emptyWithoutCreating.entryCount, 0);

  const shellOnly = await inspectModelCache(models, {
    keys: async () => ['whisper-web-shell-abc123'],
    open: async (name) => {
      assert.equal(name, 'whisper-web-shell-abc123');
      return {
        keys: async () => [{ url: 'https://localhost:8443/' }, { url: 'https://localhost:8443/index.html' }],
      };
    },
  });
  assert.equal(shellOnly.accessible, true);
  assert.equal(shellOnly.entryCount, 0);
  assert.equal(shellOnly.totalCacheEntries, 2);
  assert.equal(shellOnly.shellAssetsReady, false);
  assert.deepEqual(shellOnly.offlineReadyModelIds, []);

  const fullOffline = await inspectModelCache(models, {
    keys: async () => ['whisper-web-shell-v1', 'transformers-cache'],
    open: async (name) => {
      if (name === 'whisper-web-shell-v1') {
        return {
          keys: async () => [
            { url: 'https://localhost:8443/config/app.config.json' },
            { url: 'https://localhost:8443/config/models.json' },
            { url: 'https://localhost:8443/vendor/vad/silero_vad_legacy.onnx' },
            { url: 'https://localhost:8443/vendor/vad/vad.worklet.bundle.min.js' },
          ],
        };
      }
      return {
        keys: async () => [
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/onnx/encoder_model_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/onnx/decoder_model_merged_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/tokenizer.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-tiny/resolve/main/preprocessor_config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/decoder_model_merged_quantized.onnx' },
        ],
      };
    },
  });
  assert.equal(fullOffline.shellAssetsReady, true);
  assert.deepEqual(fullOffline.cachedModelIds, ['whisper-tiny-multilingual', 'whisper-small-multilingual']);
  assert.deepEqual(fullOffline.offlineReadyModelIds, ['whisper-tiny-multilingual']);

  const blocked = await inspectModelCache(models, {
    open: async () => {
      throw new Error('SecurityError');
    },
  });
  assert.equal(blocked.accessible, false);
  assert.deepEqual(blocked.cachedModelIds, []);
  assert.match(blocked.errorMessage, /Cache Storage/);
});

test('recognizes cached shell assets under a GitHub Pages project path', async () => {
  const inspection = await inspectModelCache([], {
    keys: async () => ['whisper-web-shell-pages'],
    open: async () => ({
      keys: async () => [
        { url: 'https://bohdanvovkotrub.github.io/boscriber/config/app.config.json' },
        { url: 'https://bohdanvovkotrub.github.io/boscriber/config/models.json' },
        { url: 'https://bohdanvovkotrub.github.io/boscriber/vendor/vad/silero_vad_legacy.onnx' },
        { url: 'https://bohdanvovkotrub.github.io/boscriber/vendor/vad/vad.worklet.bundle.min.js' },
      ],
    }),
  });
  assert.equal(inspection.shellAssetsReady, true);
});

test('hides download button and marks model available when cached on disk or loaded in RAM', () => {
  const cachedOnDisk = getModelAvailabilityState({ modelReady: false, selectedModelCached: true });
  assert.equal(cachedOnDisk.isAvailable, true);
  assert.equal(cachedOnDisk.showDownloadButton, false);
  assert.match(cachedOnDisk.statusText, /у кеші/i);

  const loadedInRam = getModelAvailabilityState({
    modelReady: true,
    selectedModelCached: true,
    inferenceDevice: 'webgpu',
  });
  assert.equal(loadedInRam.isAvailable, true);
  assert.equal(loadedInRam.showDownloadButton, false);
  assert.match(loadedInRam.statusText, /WebGPU-профіль/);

  const notCached = getModelAvailabilityState({ modelReady: false, selectedModelCached: false });
  assert.equal(notCached.isAvailable, false);
  assert.equal(notCached.showDownloadButton, true);

  const blockedCache = getModelAvailabilityState({
    modelReady: false,
    selectedModelCached: false,
    cacheAccessible: false,
  });
  assert.equal(blockedCache.isAvailable, false);
  assert.equal(blockedCache.showDownloadButton, true);
  assert.match(blockedCache.statusText, /заблоковано/i);
});

test('inspectModelCache verifies exact splitMobileProfile artifacts on iOS/Android', async () => {
  const splitModels = [
    {
      id: 'whisper-medium-multilingual',
      repository: 'onnx-community/whisper-medium-ONNX',
      splitMobileProfile: {
        platforms: ['ios', 'android'],
        executionProvider: 'wasm',
        encoderArtifact: 'onnx/encoder_model_int8.onnx',
        encoderDtype: 'int8',
        encoderBytes: 298_600_000,
        decoderArtifact: 'onnx/decoder_model_merged_q4.onnx',
        decoderDtype: 'q4',
        decoderBytes: 447_600_000,
        maxSingleArtifactBytes: 524_288_000,
        numMelBins: 80,
        hiddenSize: 1024,
        maxSourcePositions: 1500,
      },
    },
  ];

  // Wrong quantization in cache (quantized instead of int8 + q4) -> NOT cached for iOS Split
  const wrongArtifacts = await inspectModelCache(
    splitModels,
    {
      keys: async () => ['transformers-cache'],
      open: async () => ({
        keys: async () => [
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/onnx/encoder_model_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/onnx/decoder_model_merged_quantized.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/generation_config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/tokenizer.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/preprocessor_config.json' },
        ],
      }),
    },
    { platform: 'ios' },
  );
  assert.deepEqual(wrongArtifacts.cachedModelIds, []);
  assert.deepEqual(wrongArtifacts.offlineReadyModelIds, []);

  // Exact split artifacts in cache -> cached AND offline-ready on iOS
  const exactArtifacts = await inspectModelCache(
    splitModels,
    {
      keys: async () => ['transformers-cache'],
      open: async () => ({
        keys: async () => [
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/onnx/encoder_model_int8.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/onnx/decoder_model_merged_q4.onnx' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/generation_config.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/tokenizer.json' },
          { url: 'https://huggingface.co/onnx-community/whisper-medium-ONNX/resolve/main/preprocessor_config.json' },
        ],
      }),
    },
    { platform: 'ios' },
  );
  assert.deepEqual(exactArtifacts.cachedModelIds, ['whisper-medium-multilingual']);
  assert.deepEqual(exactArtifacts.offlineReadyModelIds, ['whisper-medium-multilingual']);
});
