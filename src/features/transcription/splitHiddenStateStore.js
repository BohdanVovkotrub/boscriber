export const SPLIT_HIDDEN_STATE_DIR = 'whisper-split-tmp';
export const SPLIT_MIN_FREE_STORAGE_BYTES = 32 * 1024 * 1024; // 32 MiB safety margin

function sanitizeKey(value) {
  return String(value ?? '').replace(/[^a-zA-Z0-9._-]+/g, '_').slice(0, 80) || 'item';
}

function isQuotaError(error) {
  return Boolean(
    error &&
      (error.name === 'QuotaExceededError' ||
        /quota|storage full|space/i.test(String(error.message ?? ''))),
  );
}

async function getOpfsRoot(storageManager = globalThis.navigator?.storage) {
  if (!storageManager || typeof storageManager.getDirectory !== 'function') {
    return null;
  }
  try {
    return await storageManager.getDirectory();
  } catch {
    return null;
  }
}

/**
 * Checks OPFS availability and estimated free storage headroom before starting a Split run.
 */
export async function probeSplitHiddenStateStorage({
  storageManager = globalThis.navigator?.storage,
  minFreeBytes = SPLIT_MIN_FREE_STORAGE_BYTES,
} = {}) {
  const root = await getOpfsRoot(storageManager);
  let freeBytes = null;
  if (storageManager && typeof storageManager.estimate === 'function') {
    try {
      const est = await storageManager.estimate();
      if (Number.isFinite(est?.quota) && Number.isFinite(est?.usage)) {
        freeBytes = Math.max(0, Number(est.quota) - Number(est.usage));
      }
    } catch {
      freeBytes = null;
    }
  }

  const hasEnoughSpace = freeBytes === null || freeBytes >= minFreeBytes;
  return {
    opfsAvailable: Boolean(root),
    freeBytes,
    hasEnoughSpace,
    maxRecommendedBatchSegments: root ? (hasEnoughSpace ? 3 : 1) : 1,
  };
}

/**
 * Removes stale temporary Split Whisper sessions from OPFS (e.g. after an abrupt Safari Jetsam crash).
 */
export async function cleanupAllSplitTempSessions({
  storageManager = globalThis.navigator?.storage,
  keepSessionId = null,
} = {}) {
  const root = await getOpfsRoot(storageManager);
  if (!root || typeof root.getDirectoryHandle !== 'function') {
    return { supported: false, removedSessions: 0 };
  }

  try {
    const tmpDir = await root.getDirectoryHandle(SPLIT_HIDDEN_STATE_DIR);
    if (!keepSessionId && typeof root.removeEntry === 'function') {
      await root.removeEntry(SPLIT_HIDDEN_STATE_DIR, { recursive: true });
      return { supported: true, removedSessions: 1 };
    }

    let removedSessions = 0;
    const safeKeep = keepSessionId ? sanitizeKey(keepSessionId) : null;
    if (typeof tmpDir.entries === 'function') {
      for await (const [name] of tmpDir.entries()) {
        if (safeKeep && name === safeKeep) continue;
        try {
          await tmpDir.removeEntry(name, { recursive: true });
          removedSessions += 1;
        } catch {
          // Continue removing remaining stale session directories.
        }
      }
    }
    return { supported: true, removedSessions };
  } catch {
    // Directory does not exist yet — nothing to clean.
    return { supported: true, removedSessions: 0 };
  }
}

/**
 * Temporary disk-backed (OPFS) store for Whisper `encoder_hidden_states` in Float16.
 *
 * Strictly enforces:
 * - No unbounded RAM accumulation: when OPFS is unavailable, only a single-segment
 *   (<= 1 item) controlled in-memory slot is allowed; writing a second item throws.
 * - Full metadata validation on read (sessionId, modelId, dtype, dims) so stale or
 *   corrupted tensors are never fed into a mismatched Decoder session.
 */
export async function createSplitHiddenStateStore({
  sessionId,
  modelId,
  storageManager = globalThis.navigator?.storage,
  allowSingleSegmentMemoryFallback = true,
} = {}) {
  if (!sessionId || !modelId) {
    throw new Error('Split hidden state store requires sessionId and modelId.');
  }

  const safeSessionId = sanitizeKey(sessionId);
  const root = await getOpfsRoot(storageManager);
  let sessionDir = null;

  if (root && typeof root.getDirectoryHandle === 'function') {
    try {
      const parentDir = await root.getDirectoryHandle(SPLIT_HIDDEN_STATE_DIR, { create: true });
      sessionDir = await parentDir.getDirectoryHandle(safeSessionId, { create: true });
    } catch (error) {
      if (isQuotaError(error)) {
        const quotaErr = new Error('Недостатньо вільного місця в сховищі пристрою для тимчасових даних моделі.');
        quotaErr.name = 'QuotaExceededError';
        throw quotaErr;
      }
      sessionDir = null;
    }
  }

  const backend = sessionDir ? 'opfs' : 'single-segment-memory';
  if (!sessionDir && !allowSingleSegmentMemoryFallback) {
    throw new Error('Тимчасове дискове сховище OPFS недоступне у цьому браузері.');
  }

  /** @type {Map<string, { data: Uint16Array; meta: Record<string, unknown> }>} */
  const singleSlot = new Map();

  function validateMeta(meta, expectedSegmentId) {
    if (!meta || typeof meta !== 'object') {
      throw new Error('Пошкоджені метадані проміжного тензора.');
    }
    if (meta.sessionId !== safeSessionId || meta.modelId !== modelId || meta.segmentId !== expectedSegmentId) {
      throw new Error('Невідповідність сесії або моделі для проміжного тензора.');
    }
    if (meta.dtype !== 'float16' || !Array.isArray(meta.dims) || meta.dims.length !== 3) {
      throw new Error('Некоректний формат проміжного тензора (очікується float16 [B, T, D]).');
    }
  }

  async function writeBinaryFile(dir, fileName, bytes) {
    const fileHandle = await dir.getFileHandle(fileName, { create: true });
    if (typeof fileHandle.createSyncAccessHandle === 'function') {
      const syncHandle = await fileHandle.createSyncAccessHandle();
      try {
        syncHandle.truncate(0);
        syncHandle.write(bytes, { at: 0 });
        syncHandle.flush();
      } finally {
        syncHandle.close();
      }
      return;
    }
    const writable = await fileHandle.createWritable();
    try {
      await writable.write(bytes);
    } finally {
      await writable.close();
    }
  }

  async function readBinaryFile(dir, fileName) {
    const fileHandle = await dir.getFileHandle(fileName);
    const file = await fileHandle.getFile();
    return new Uint8Array(await file.arrayBuffer());
  }

  return {
    backend,
    sessionId: safeSessionId,
    maxSafeBatchSegments: backend === 'opfs' ? 6 : 1,

    async writeSegment(segmentId, data, { dims, dtype = 'float16' } = {}) {
      if (!(data instanceof Uint16Array) || data.length === 0) {
        throw new TypeError('Expected non-empty Uint16Array (float16) for hidden states.');
      }
      if (!Array.isArray(dims) || dims.length !== 3) {
        throw new TypeError('Expected 3D tensor dims [batch, seqLen, hiddenSize].');
      }
      const expectedElements = dims[0] * dims[1] * dims[2];
      if (expectedElements !== data.length) {
        throw new Error(`Розмір тензора (${data.length}) не відповідає формі [${dims.join(', ')}].`);
      }

      const safeSegId = sanitizeKey(segmentId);
      const meta = {
        sessionId: safeSessionId,
        modelId,
        segmentId: safeSegId,
        dtype,
        dims,
        byteLength: data.byteLength,
      };

      if (sessionDir) {
        try {
          const rawBytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          const metaBytes = new TextEncoder().encode(JSON.stringify(meta));
          await writeBinaryFile(sessionDir, `${safeSegId}.f16`, rawBytes);
          await writeBinaryFile(sessionDir, `${safeSegId}.meta.json`, metaBytes);
          return meta;
        } catch (error) {
          if (isQuotaError(error)) {
            const quotaErr = new Error('Недостатньо вільного місця в сховищі пристрою для проміжних даних.');
            quotaErr.name = 'QuotaExceededError';
            throw quotaErr;
          }
          throw error;
        }
      }

      // Strictly bounded 1-segment fallback: never accumulate multiple hidden states in RAM.
      if (singleSlot.size >= 1 && !singleSlot.has(safeSegId)) {
        throw new Error('Без OPFS дозволено зберігати лише один проміжний сегмент у пам’яті за раз.');
      }
      singleSlot.set(safeSegId, { data: data.slice(), meta });
      return meta;
    },

    async readSegment(segmentId) {
      const safeSegId = sanitizeKey(segmentId);
      if (sessionDir) {
        const metaBytes = await readBinaryFile(sessionDir, `${safeSegId}.meta.json`);
        const meta = JSON.parse(new TextDecoder().decode(metaBytes));
        validateMeta(meta, safeSegId);

        const rawBytes = await readBinaryFile(sessionDir, `${safeSegId}.f16`);
        if (rawBytes.byteLength !== meta.byteLength || rawBytes.byteLength % 2 !== 0) {
          throw new Error('Проміжний файл тензора пошкоджено або обрізано.');
        }
        const aligned = rawBytes.byteOffset % 2 === 0
          ? new Uint16Array(rawBytes.buffer, rawBytes.byteOffset, rawBytes.byteLength / 2)
          : new Uint16Array(rawBytes.slice().buffer);
        return { data: aligned, meta };
      }

      const entry = singleSlot.get(safeSegId);
      if (!entry) {
        throw new Error(`Проміжний сегмент ${safeSegId} не знайдено.`);
      }
      validateMeta(entry.meta, safeSegId);
      return { data: entry.data, meta: entry.meta };
    },

    async deleteSegment(segmentId) {
      const safeSegId = sanitizeKey(segmentId);
      if (sessionDir && typeof sessionDir.removeEntry === 'function') {
        await Promise.allSettled([
          sessionDir.removeEntry(`${safeSegId}.f16`),
          sessionDir.removeEntry(`${safeSegId}.meta.json`),
        ]);
        return;
      }
      singleSlot.delete(safeSegId);
    },

    async cleanupSession() {
      singleSlot.clear();
      if (root && sessionDir) {
        try {
          const parentDir = await root.getDirectoryHandle(SPLIT_HIDDEN_STATE_DIR);
          await parentDir.removeEntry(safeSessionId, { recursive: true });
        } catch {
          // Already removed or missing.
        }
        sessionDir = null;
      }
    },
  };
}
