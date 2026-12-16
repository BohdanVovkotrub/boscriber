import { TRANSFORMERS_CACHE_NAME } from '../models/modelCache.js';
import type { ModelOption } from '../models/modelCatalog';
import type { SplitMobileProfile } from '../models/modelCatalog';

const HF_REMOTE_HOST = 'https://huggingface.co';

export function buildHuggingFaceArtifactUrl(repository: string, artifactPath: string, revision = 'main') {
  const cleanRepo = repository.replace(/^\/+|\/+$/g, '');
  const cleanPath = artifactPath.replace(/^\/+/, '');
  return `${HF_REMOTE_HOST}/${cleanRepo}/resolve/${encodeURIComponent(revision)}/${cleanPath}`;
}

export interface LoadArtifactOptions {
  maxBytes?: number;
  signal?: AbortSignal;
  onProgress?: (percent: number) => void;
  cacheStorage?: CacheStorage | null;
  returnBytes?: boolean;
}

/**
 * Loads a single Hugging Face model artifact from `transformers-cache` (100% offline when cached)
 * or streams it from Hugging Face with real byte progress and stores it in `transformers-cache`
 * under the exact URL that Transformers.js and `inspectModelCache()` use.
 */
export async function loadCachedHuggingFaceArtifact(
  repository: string,
  artifactPath: string,
  options: LoadArtifactOptions = {},
): Promise<Uint8Array> {
  const {
    maxBytes,
    signal,
    onProgress,
    cacheStorage = typeof caches !== 'undefined' ? caches : null,
    returnBytes = true,
  } = options;

  if (signal?.aborted) {
    throw new DOMException('Операцію скасовано.', 'AbortError');
  }

  const url = buildHuggingFaceArtifactUrl(repository, artifactPath);

  if (cacheStorage && typeof cacheStorage.open === 'function') {
    try {
      const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        if (!returnBytes) {
          const cachedLenHeader = cached.headers.get('content-length');
          const cachedLen = cachedLenHeader ? Number(cachedLenHeader) : 0;
          if (typeof maxBytes === 'number' && maxBytes > 0 && cachedLen > maxBytes) {
            throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
          }
          onProgress?.(100);
          return new Uint8Array(0);
        }
        const buf = await cached.arrayBuffer();
        if (buf.byteLength > 0) {
          if (typeof maxBytes === 'number' && maxBytes > 0 && buf.byteLength > maxBytes) {
            throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
          }
          onProgress?.(100);
          return new Uint8Array(buf);
        }
      }
    } catch (error) {
      if (error instanceof Error && /перевищує безпечний ліміт/i.test(error.message)) {
        throw error;
      }
      // Fall through to network fetch if cache read failed.
    }
  }

  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Не вдалося завантажити ${artifactPath} (${response.status}).`);
  }

  const contentLengthHeader = response.headers.get('content-length');
  const totalBytes = contentLengthHeader ? Number(contentLengthHeader) : 0;
  if (typeof maxBytes === 'number' && maxBytes > 0 && totalBytes > maxBytes) {
    throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
  }

  let bytes: Uint8Array;
  if (response.body && typeof response.body.getReader === 'function' && totalBytes > 0) {
    const reader = response.body.getReader();
    const chunks: Uint8Array[] = [];
    let received = 0;
    let lastReported = -1;

    while (true) {
      if (signal?.aborted) {
        await reader.cancel().catch(() => {});
        throw new DOMException('Операцію скасовано.', 'AbortError');
      }
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        received += value.byteLength;
        if (typeof maxBytes === 'number' && maxBytes > 0 && received > maxBytes) {
          await reader.cancel().catch(() => {});
          throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
        }
        chunks.push(value);
        const pct = Math.min(99, Math.max(1, Math.floor((received / totalBytes) * 100)));
        if (pct !== lastReported) {
          lastReported = pct;
          onProgress?.(pct);
        }
      }
    }

    bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    chunks.length = 0;
  } else {
    const buf = await response.arrayBuffer();
    if (typeof maxBytes === 'number' && maxBytes > 0 && buf.byteLength > maxBytes) {
      throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
    }
    bytes = new Uint8Array(buf);
  }

  onProgress?.(100);

  if (cacheStorage && typeof cacheStorage.open === 'function') {
    try {
      const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
      // Pass bytes directly without duplicating a ~450 MB Uint8Array in mobile RAM.
      const bodySlice =
        bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
          ? (bytes.buffer as ArrayBuffer)
          : bytes.slice().buffer;
      await cache.put(
        url,
        new Response(bodySlice, {
          status: 200,
          headers: {
            'Content-Type': response.headers.get('content-type') || 'application/octet-stream',
            'Content-Length': String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Cache persistence is best-effort if quota is tight; caller still has bytes.
    }
  }

  return returnBytes ? bytes : new Uint8Array(0);
}

export interface CachedArtifactBlobHandle {
  blobUrl: string;
  byteLength: number;
  revoke: () => void;
}

/**
 * Returns a temporary Blob URL backed directly by `transformers-cache` (zero extra
 * 300-450 MB Uint8Array copy kept alive in worker JS heap during `InferenceSession.create()`).
 * Falls back to streaming into cache (or creating an in-memory Blob if CacheStorage is blocked).
 */
export async function loadCachedHuggingFaceArtifactBlobUrl(
  repository: string,
  artifactPath: string,
  options: Omit<LoadArtifactOptions, 'returnBytes'> = {},
): Promise<CachedArtifactBlobHandle> {
  const {
    maxBytes,
    signal,
    onProgress,
    cacheStorage = typeof caches !== 'undefined' ? caches : null,
  } = options;

  if (signal?.aborted) {
    throw new DOMException('Операцію скасовано.', 'AbortError');
  }

  const url = buildHuggingFaceArtifactUrl(repository, artifactPath);

  const tryOpenFromCache = async (): Promise<CachedArtifactBlobHandle | null> => {
    if (!cacheStorage || typeof cacheStorage.open !== 'function') return null;
    try {
      const cache = await cacheStorage.open(TRANSFORMERS_CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        const blob = await cached.blob();
        if (blob.size > 0) {
          if (typeof maxBytes === 'number' && maxBytes > 0 && blob.size > maxBytes) {
            throw new Error(`Файл моделі ${artifactPath} перевищує безпечний ліміт розміру.`);
          }
          const blobUrl = URL.createObjectURL(blob);
          // Do NOT emit download progress when opening an already-cached artifact —
          // otherwise every disposable Encoder/Decoder worker launch spikes UI progress to 100%.
          return {
            blobUrl,
            byteLength: blob.size,
            revoke: () => {
              try {
                URL.revokeObjectURL(blobUrl);
              } catch {
                // Ignore revoke errors.
              }
            },
          };
        }
      }
    } catch (error) {
      if (error instanceof Error && /перевищує безпечний ліміт/i.test(error.message)) {
        throw error;
      }
    }
    return null;
  };

  const cachedHandle = await tryOpenFromCache();
  if (cachedHandle) return cachedHandle;

  // Not yet cached -> download into Cache Storage first, then open as disk-backed Blob.
  const downloaded = await loadCachedHuggingFaceArtifact(repository, artifactPath, {
    maxBytes,
    signal,
    onProgress,
    cacheStorage,
    returnBytes: !cacheStorage,
  });

  const postCacheHandle = await tryOpenFromCache();
  if (postCacheHandle) return postCacheHandle;

  // Fallback when Cache Storage is unavailable (e.g. private browsing).
  const bytes = downloaded.byteLength > 0
    ? downloaded
    : await loadCachedHuggingFaceArtifact(repository, artifactPath, {
        maxBytes,
        signal,
        cacheStorage: null,
        returnBytes: true,
      });
  const blob = new Blob([bytes.buffer as ArrayBuffer], { type: 'application/octet-stream' });
  const blobUrl = URL.createObjectURL(blob);
  return {
    blobUrl,
    byteLength: blob.size,
    revoke: () => {
      try {
        URL.revokeObjectURL(blobUrl);
      } catch {
        // Ignore revoke errors.
      }
    },
  };
}

export async function loadCachedJsonConfig<T = Record<string, unknown>>(
  repository: string,
  artifactPath: string,
  signal?: AbortSignal,
): Promise<T> {
  const bytes = await loadCachedHuggingFaceArtifact(repository, artifactPath, { signal });
  return JSON.parse(new TextDecoder().decode(bytes)) as T;
}

/**
 * Streams all artifacts required by a Split Mobile profile into `transformers-cache`
 * sequentially (one file at a time, without creating any ONNX InferenceSession in RAM),
 * so pre-downloading Medium or Large-v3 Turbo on iPhone never triggers a 2x session-init OOM.
 */
export async function preloadSplitModelArtifacts(
  model: ModelOption,
  profile: SplitMobileProfile,
  options: {
    signal?: AbortSignal;
    onProgress?: (percent: number, artifact: string) => void;
  } = {},
): Promise<void> {
  const { signal, onProgress } = options;
  const requiredSmallFiles = [
    'config.json',
    'generation_config.json',
    'preprocessor_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
  ];
  const optionalSmallFiles = ['vocab.json', 'merges.txt', 'added_tokens.json', 'normalizer.json'];

  for (const file of requiredSmallFiles) {
    await loadCachedHuggingFaceArtifact(model.repository, file, { signal, returnBytes: false });
  }
  for (const file of optionalSmallFiles) {
    await loadCachedHuggingFaceArtifact(model.repository, file, { signal, returnBytes: false }).catch(() => {});
  }

  const encoderWeight = profile.encoderBytes ?? 1;
  const decoderWeight = profile.decoderBytes ?? 1;
  const totalWeight = encoderWeight + decoderWeight;

  // Stream Encoder ONNX to disk cache, then drop buffer before streaming Decoder ONNX.
  await loadCachedHuggingFaceArtifact(model.repository, profile.encoderArtifact, {
    maxBytes: profile.maxSingleArtifactBytes,
    signal,
    returnBytes: false,
    onProgress: (pct) => {
      const globalPct = Math.min(99, Math.max(1, Math.round((pct * encoderWeight) / totalWeight)));
      onProgress?.(globalPct, profile.encoderArtifact);
    },
  });

  await loadCachedHuggingFaceArtifact(model.repository, profile.decoderArtifact, {
    maxBytes: profile.maxSingleArtifactBytes,
    signal,
    returnBytes: false,
    onProgress: (pct) => {
      const globalPct = Math.min(
        100,
        Math.max(1, Math.round(((encoderWeight * 100) + pct * decoderWeight) / totalWeight)),
      );
      onProgress?.(globalPct, profile.decoderArtifact);
    },
  });
}
