import assert from 'node:assert/strict';
import { existsSync, statSync } from 'node:fs';
import test from 'node:test';

const requiredRuntimeFiles = [
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
  'ort-wasm-simd-threaded.jspi.mjs',
  'ort-wasm-simd-threaded.jspi.wasm',
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
];

test('production build stages the local VAD model, AudioWorklet, and ONNX Runtime backend assets', () => {
  const assetDirectory = new URL('../dist/vendor/vad/', import.meta.url);
  for (const file of ['silero_vad_legacy.onnx', 'vad.worklet.bundle.min.js', ...requiredRuntimeFiles]) {
    const url = new URL(file, assetDirectory);
    assert.equal(existsSync(url), true, `${file} should be served locally`);
    assert.ok(statSync(url).size > 0, `${file} should not be empty`);
  }
});
