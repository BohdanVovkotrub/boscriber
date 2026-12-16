import assert from 'node:assert/strict';
import test from 'node:test';
import {
  cleanupIncompleteCachedModels,
  clearBrowserModelCaches,
  purgeModelRepositoryFromCache,
} from '../src/features/models/modelCache.js';

function createFakeCacheStorage(initialEntriesByCache) {
  const cachesMap = new Map(
    Object.entries(initialEntriesByCache).map(([name, urls]) => [
      name,
      new Set(urls),
    ]),
  );
  const events = [];

  return {
    cachesMap,
    events,
    storage: {
      has: async (name) => cachesMap.has(name),
      keys: async () => Array.from(cachesMap.keys()),
      open: async (name) => {
        if (!cachesMap.has(name)) cachesMap.set(name, new Set());
        const entries = cachesMap.get(name);
        return {
          keys: async () => Array.from(entries).map((url) => ({ url })),
          delete: async (req) => {
            const url = typeof req === 'string' ? req : req.url;
            events.push(`entry:${name}:${url}`);
            return entries.delete(url);
          },
        };
      },
      delete: async (name) => {
        events.push(`cache:${name}`);
        return cachesMap.delete(name);
      },
    },
  };
}

test('deletes Transformers.js and ONNX model caches entry-by-entry before deleting the cache bucket', async () => {
  const fake = createFakeCacheStorage({
    'transformers-cache': [
      'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/decoder_model_merged_quantized.onnx',
    ],
    'experimental_transformers-hash-cache': ['https://example.com/hash'],
    'app-unrelated-cache': ['https://example.com/keep'],
  });

  const result = await clearBrowserModelCaches(fake.storage);
  assert.equal(result.supported, true);
  assert.deepEqual(result.deletedCaches, [
    'transformers-cache',
    'experimental_transformers-hash-cache',
  ]);
  assert.equal(result.deletedEntries, 3);
  assert.deepEqual(Array.from(fake.cachesMap.keys()), ['app-unrelated-cache']);
  assert.ok(
    fake.events.indexOf('entry:transformers-cache:https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx') <
      fake.events.indexOf('cache:transformers-cache'),
  );
});

test('handles environments where CacheStorage is unavailable', async () => {
  assert.deepEqual(await clearBrowserModelCaches(undefined), {
    supported: false,
    deletedCaches: [],
    deletedEntries: 0,
  });
});

test('purges only files belonging to a specific model repository from transformers-cache', async () => {
  const fake = createFakeCacheStorage({
    'transformers-cache': [
      'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-medium/resolve/main/onnx/encoder_model_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-medium/resolve/main/tokenizer.json',
    ],
  });

  const result = await purgeModelRepositoryFromCache('onnx-community/whisper-medium', fake.storage);
  assert.equal(result.supported, true);
  assert.equal(result.deletedEntries, 2);
  assert.deepEqual(Array.from(fake.cachesMap.get('transformers-cache')), [
    'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx',
  ]);
});

test('removes incomplete cached models while preserving complete models', async () => {
  const models = [
    { id: 'whisper-small-multilingual', repository: 'onnx-community/whisper-small' },
    { id: 'whisper-medium-multilingual', repository: 'onnx-community/whisper-medium' },
  ];
  const fake = createFakeCacheStorage({
    'transformers-cache': [
      'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/decoder_model_merged_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-medium/resolve/main/onnx/encoder_model_quantized.onnx',
      'https://huggingface.co/onnx-community/whisper-medium/resolve/main/config.json',
    ],
  });

  const result = await cleanupIncompleteCachedModels(models, fake.storage);
  assert.equal(result.supported, true);
  assert.deepEqual(result.cleanedModelIds, ['whisper-medium-multilingual']);
  assert.equal(result.deletedEntries, 2);
  assert.deepEqual(Array.from(fake.cachesMap.get('transformers-cache')), [
    'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/encoder_model_quantized.onnx',
    'https://huggingface.co/onnx-community/whisper-small/resolve/main/onnx/decoder_model_merged_quantized.onnx',
  ]);
});
