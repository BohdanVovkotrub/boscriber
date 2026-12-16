import assert from 'node:assert/strict';
import test from 'node:test';
import { WebGpuInferenceError } from '../src/features/transcription/inferenceError.js';
import { runSegmentsWithFallback } from '../src/features/transcription/segmentRunner.js';

test('falls back at the failed segment without rerunning completed segments', async () => {
  const calls = [];
  let loadedWasm = 0;
  const result = await runSegmentsWithFallback(
    ['a', 'b', 'c', 'd'],
    'webgpu',
    async (segment, device) => {
      calls.push(`${device}:${segment}`);
      if (segment === 'c' && device === 'webgpu') throw new WebGpuInferenceError(new Error('GPU backend failed'));
      return segment.toUpperCase();
    },
    async () => { loadedWasm += 1; },
  );

  assert.deepEqual(result, ['A', 'B', 'C', 'D']);
  assert.deepEqual(calls, ['webgpu:a', 'webgpu:b', 'webgpu:c', 'wasm:c', 'wasm:d']);
  assert.equal(loadedWasm, 1);
});

test('does not switch to WASM for pipeline post-processing errors', async () => {
  const calls = [];
  let loadedWasm = 0;

  await assert.rejects(
    runSegmentsWithFallback(
      ['a', 'b', 'c'],
      'webgpu',
      async (segment, device) => {
        calls.push(`${device}:${segment}`);
        if (segment === 'c') throw new Error('token_ids must be a non-empty array of integers.');
        return segment;
      },
      async () => { loadedWasm += 1; },
    ),
    /token_ids must be a non-empty array of integers/,
  );

  assert.deepEqual(calls, ['webgpu:a', 'webgpu:b', 'webgpu:c']);
  assert.equal(loadedWasm, 0);
});

test('does not retry a failed WASM segment', async () => {
  await assert.rejects(
    runSegmentsWithFallback(['a'], 'wasm', async () => { throw new Error('WASM failed'); }, async () => {}),
    /WASM failed/,
  );
});
