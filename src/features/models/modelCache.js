const MODEL_CACHE_NAME_PATTERN = /(transformers|onnx|whisper)/i;
export const TRANSFORMERS_CACHE_NAME = 'transformers-cache';

function getRequestUrl(request) {
  return typeof request === 'string' ? request : String(request?.url ?? '');
}

/**
 * Deletes every individual entry inside a cache before deleting the cache itself.
 * WebKit/iOS Safari can retain blob storage longer when `caches.delete()` is called alone.
 */
export async function emptyAndDeleteCache(cacheStorage, cacheName) {
  if (!cacheStorage || typeof cacheStorage.delete !== 'function') {
    return { deleted: false, deletedEntries: 0 };
  }

  let deletedEntries = 0;
  if (typeof cacheStorage.open === 'function') {
    try {
      const cache = await cacheStorage.open(cacheName);
      if (cache && typeof cache.keys === 'function' && typeof cache.delete === 'function') {
        const requests = await cache.keys();
        for (const request of requests) {
          try {
            if (await cache.delete(request)) {
              deletedEntries += 1;
            }
          } catch {
            // Continue deleting remaining entries.
          }
        }
      }
    } catch {
      // Ignore cache open errors and still attempt top-level cache deletion.
    }
  }

  const deleted = Boolean(await cacheStorage.delete(cacheName));
  return { deleted, deletedEntries };
}

/** Removes Transformers.js / ONNX browser caches for this origin (entry-by-entry first). */
export async function clearBrowserModelCaches(cacheStorage = globalThis.caches) {
  if (
    !cacheStorage ||
    typeof cacheStorage.keys !== 'function' ||
    typeof cacheStorage.delete !== 'function'
  ) {
    return { supported: false, deletedCaches: [], deletedEntries: 0 };
  }

  const keys = await cacheStorage.keys();
  const deletedCaches = [];
  let deletedEntries = 0;

  for (const key of keys) {
    if (!MODEL_CACHE_NAME_PATTERN.test(key)) continue;
    const result = await emptyAndDeleteCache(cacheStorage, key);
    deletedEntries += result.deletedEntries;
    if (result.deleted) deletedCaches.push(key);
  }

  return { supported: true, deletedCaches, deletedEntries };
}

/** Removes all cached files belonging to a specific model repository from `transformers-cache`. */
export async function purgeModelRepositoryFromCache(repository, cacheStorage = globalThis.caches) {
  if (!repository || !cacheStorage || typeof cacheStorage.open !== 'function') {
    return { supported: false, deletedEntries: 0 };
  }

  try {
    if (typeof cacheStorage.has === 'function' && !(await cacheStorage.has(TRANSFORMERS_CACHE_NAME))) {
      return { supported: true, deletedEntries: 0 };
    }
    const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
    if (!cache || typeof cache.keys !== 'function' || typeof cache.delete !== 'function') {
      return { supported: false, deletedEntries: 0 };
    }

    const repoMarker = `/${repository}/`;
    const requests = await cache.keys();
    let deletedEntries = 0;

    for (const request of requests) {
      if (!getRequestUrl(request).includes(repoMarker)) continue;
      if (await cache.delete(request)) {
        deletedEntries += 1;
      }
    }

    return { supported: true, deletedEntries };
  } catch {
    return { supported: false, deletedEntries: 0 };
  }
}

/**
 * Finds models in `transformers-cache` that have partial files (missing encoder or decoder ONNX)
 * and removes their orphaned entries so interrupted downloads do not waste device storage.
 */
export async function cleanupIncompleteCachedModels(models = [], cacheStorage = globalThis.caches) {
  if (!cacheStorage || typeof cacheStorage.open !== 'function') {
    return { supported: false, cleanedModelIds: [], deletedEntries: 0 };
  }

  try {
    if (typeof cacheStorage.has === 'function' && !(await cacheStorage.has(TRANSFORMERS_CACHE_NAME))) {
      return { supported: true, cleanedModelIds: [], deletedEntries: 0 };
    }
    const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
    if (!cache || typeof cache.keys !== 'function' || typeof cache.delete !== 'function') {
      return { supported: false, cleanedModelIds: [], deletedEntries: 0 };
    }

    const requests = await cache.keys();
    const cleanedModelIds = [];
    let deletedEntries = 0;

    for (const model of models) {
      if (!model?.id || !model?.repository) continue;
      const repoMarker = `/${model.repository}/`;
      const modelRequests = requests.filter((req) => getRequestUrl(req).includes(repoMarker));
      if (modelRequests.length === 0) continue;

      const hasEncoder = modelRequests.some((req) => /encoder_model.*\.onnx/i.test(getRequestUrl(req)));
      const hasDecoder = modelRequests.some((req) => /decoder_model_merged.*\.onnx/i.test(getRequestUrl(req)));
      if (hasEncoder && hasDecoder) continue;

      let removedForModel = 0;
      for (const req of modelRequests) {
        if (await cache.delete(req)) {
          removedForModel += 1;
        }
      }
      if (removedForModel > 0) {
        cleanedModelIds.push(model.id);
        deletedEntries += removedForModel;
      }
    }

    return { supported: true, cleanedModelIds, deletedEntries };
  } catch {
    return { supported: false, cleanedModelIds: [], deletedEntries: 0 };
  }
}
