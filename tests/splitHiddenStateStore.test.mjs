import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cleanupAllSplitTempSessions,
  createSplitHiddenStateStore,
  probeSplitHiddenStateStorage,
  SPLIT_HIDDEN_STATE_DIR,
} from '../src/features/transcription/splitHiddenStateStore.js';

function createMockOpfs({ useSyncHandle = true, failWriteWithQuota = false, freeBytes = 500 * 1024 * 1024 } = {}) {
  const rootTree = new Map();

  function makeFileHandle(parentMap, name) {
    return {
      kind: 'file',
      name,
      async getFile() {
        const bytes = parentMap.get(name);
        if (!(bytes instanceof Uint8Array)) throw new Error('File not found');
        return {
          async arrayBuffer() {
            return bytes.slice().buffer;
          },
        };
      },
      ...(useSyncHandle
        ? {
            async createSyncAccessHandle() {
              let buf = new Uint8Array(0);
              return {
                truncate(size) {
                  buf = new Uint8Array(size);
                },
                write(bytes) {
                  if (failWriteWithQuota) {
                    const err = new Error('Quota exceeded');
                    err.name = 'QuotaExceededError';
                    throw err;
                  }
                  buf = new Uint8Array(bytes.slice());
                  return buf.byteLength;
                },
                flush() {
                  parentMap.set(name, buf);
                },
                close() {},
              };
            },
          }
        : {
            async createWritable() {
              let buf = new Uint8Array(0);
              return {
                async write(bytes) {
                  if (failWriteWithQuota) {
                    const err = new Error('Quota exceeded');
                    err.name = 'QuotaExceededError';
                    throw err;
                  }
                  buf = new Uint8Array(bytes.slice());
                },
                async close() {
                  parentMap.set(name, buf);
                },
              };
            },
          }),
    };
  }

  function makeDirHandle(map, name) {
    return {
      kind: 'directory',
      name,
      async getDirectoryHandle(childName, { create = false } = {}) {
        let child = map.get(childName);
        if (!child) {
          if (!create) throw new Error(`Dir not found: ${childName}`);
          child = new Map();
          map.set(childName, child);
        }
        return makeDirHandle(child, childName);
      },
      async getFileHandle(childName, { create = false } = {}) {
        if (!map.has(childName) && !create) {
          throw new Error(`File not found: ${childName}`);
        }
        if (!map.has(childName)) {
          map.set(childName, new Uint8Array(0));
        }
        return makeFileHandle(map, childName);
      },
      async removeEntry(childName) {
        map.delete(childName);
      },
      async *entries() {
        for (const [k, v] of map.entries()) {
          yield [k, v instanceof Map ? makeDirHandle(v, k) : makeFileHandle(map, k)];
        }
      },
    };
  }

  return {
    rootTree,
    storageManager: {
      async getDirectory() {
        return makeDirHandle(rootTree, '');
      },
      async estimate() {
        return { quota: freeBytes + 10_000_000, usage: 10_000_000 };
      },
    },
  };
}

test('OPFS store writes, validates metadata, reads, deletes per segment, and cleans up session', async () => {
  const { rootTree, storageManager } = createMockOpfs({ useSyncHandle: true });
  const store = await createSplitHiddenStateStore({
    sessionId: 'sess-1',
    modelId: 'whisper-medium-multilingual',
    storageManager,
  });

  assert.equal(store.backend, 'opfs');
  assert.equal(store.maxSafeBatchSegments, 6);

  const payload = new Uint16Array([15360, 16384, 49152, 17408, 1234, 5678]);
  await store.writeSegment('seg-0', payload, { dims: [1, 2, 3] });

  const loaded = await store.readSegment('seg-0');
  assert.deepEqual(Array.from(loaded.data), Array.from(payload));
  assert.equal(loaded.meta.modelId, 'whisper-medium-multilingual');
  assert.deepEqual(loaded.meta.dims, [1, 2, 3]);

  // Delete single segment removes both .f16 and .meta.json
  await store.deleteSegment('seg-0');
  const sessionMap = rootTree.get(SPLIT_HIDDEN_STATE_DIR).get('sess-1');
  assert.equal(sessionMap.size, 0);

  await store.cleanupSession();
  assert.equal(rootTree.get(SPLIT_HIDDEN_STATE_DIR).has('sess-1'), false);
});

test('OPFS store supports createWritable fallback and rejects mismatched model metadata', async () => {
  const { rootTree, storageManager } = createMockOpfs({ useSyncHandle: false });
  const storeA = await createSplitHiddenStateStore({
    sessionId: 'sess-2',
    modelId: 'whisper-medium-multilingual',
    storageManager,
  });

  await storeA.writeSegment('seg-a', new Uint16Array([1, 2, 3, 4]), { dims: [1, 2, 2] });

  // Open same session with a different modelId -> must reject reading mismatched tensor
  const storeWrongModel = await createSplitHiddenStateStore({
    sessionId: 'sess-2',
    modelId: 'whisper-large-v3-turbo',
    storageManager,
  });
  await assert.rejects(storeWrongModel.readSegment('seg-a'), /Невідповідність сесії або моделі/);

  // Truncate .f16 file on disk -> must detect corruption
  rootTree.get(SPLIT_HIDDEN_STATE_DIR).get('sess-2').set('seg-a.f16', new Uint8Array([1, 2]));
  await assert.rejects(storeA.readSegment('seg-a'), /пошкоджено або обрізано/i);
});

test('OPFS store surfaces QuotaExceededError cleanly and cleans stale sessions', async () => {
  const { storageManager: quotaStorage } = createMockOpfs({ failWriteWithQuota: true });
  const store = await createSplitHiddenStateStore({
    sessionId: 'sess-q',
    modelId: 'whisper-medium-multilingual',
    storageManager: quotaStorage,
  });
  await assert.rejects(
    store.writeSegment('seg-0', new Uint16Array([1, 2]), { dims: [1, 1, 2] }),
    (err) => err?.name === 'QuotaExceededError',
  );

  // Stale session cleanup keeps active session and removes old ones
  const { rootTree, storageManager } = createMockOpfs();
  const s1 = await createSplitHiddenStateStore({ sessionId: 'old-1', modelId: 'm', storageManager });
  const s2 = await createSplitHiddenStateStore({ sessionId: 'active-2', modelId: 'm', storageManager });
  await s1.writeSegment('seg', new Uint16Array([1, 2]), { dims: [1, 1, 2] });
  await s2.writeSegment('seg', new Uint16Array([3, 4]), { dims: [1, 1, 2] });

  const clean = await cleanupAllSplitTempSessions({ storageManager, keepSessionId: 'active-2' });
  assert.equal(clean.removedSessions, 1);
  assert.equal(rootTree.get(SPLIT_HIDDEN_STATE_DIR).has('old-1'), false);
  assert.equal(rootTree.get(SPLIT_HIDDEN_STATE_DIR).has('active-2'), true);
});

test('probeSplitHiddenStateStorage detects low free disk headroom', async () => {
  const lowDisk = createMockOpfs({ freeBytes: 5 * 1024 * 1024 });
  const probe = await probeSplitHiddenStateStorage({ storageManager: lowDisk.storageManager });
  assert.equal(probe.opfsAvailable, true);
  assert.equal(probe.hasEnoughSpace, false);
  assert.equal(probe.maxRecommendedBatchSegments, 1);
});

test('when OPFS is unavailable, fallback strictly enforces max 1 segment in RAM', async () => {
  const noOpfsStorage = {};
  await assert.rejects(
    createSplitHiddenStateStore({
      sessionId: 's',
      modelId: 'm',
      storageManager: noOpfsStorage,
      allowSingleSegmentMemoryFallback: false,
    }),
    /OPFS недоступне/,
  );

  const fallback = await createSplitHiddenStateStore({
    sessionId: 's',
    modelId: 'm',
    storageManager: noOpfsStorage,
    allowSingleSegmentMemoryFallback: true,
  });
  assert.equal(fallback.backend, 'single-segment-memory');
  assert.equal(fallback.maxSafeBatchSegments, 1);

  await fallback.writeSegment('seg-0', new Uint16Array([10, 20]), { dims: [1, 1, 2] });
  // Attempting to accumulate a 2nd segment in RAM without deleting seg-0 MUST throw
  await assert.rejects(
    fallback.writeSegment('seg-1', new Uint16Array([30, 40]), { dims: [1, 1, 2] }),
    /лише один проміжний сегмент/,
  );

  // Deleting seg-0 frees the single slot for seg-1
  await fallback.deleteSegment('seg-0');
  await fallback.writeSegment('seg-1', new Uint16Array([30, 40]), { dims: [1, 1, 2] });
  const loaded = await fallback.readSegment('seg-1');
  assert.deepEqual(Array.from(loaded.data), [30, 40]);
});
