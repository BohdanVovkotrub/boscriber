import assert from 'node:assert/strict';
import test from 'node:test';
import {
  chooseInferenceDevices,
  isIosDevice,
  probeWebGpuCapabilities,
  resolveInferencePlan,
} from '../src/features/transcription/inferenceDevice.js';

test('uses WebGPU first only when an adapter can be acquired, with WASM fallback', async () => {
  assert.deepEqual(await chooseInferenceDevices({ requestAdapter: async () => ({}) }), ['webgpu', 'wasm']);
  assert.deepEqual(await chooseInferenceDevices({ requestAdapter: async () => null }), ['wasm']);
  assert.deepEqual(await chooseInferenceDevices(null), ['wasm']);
});

test('falls back when WebGPU adapter probing rejects', async () => {
  assert.deepEqual(
    await chooseInferenceDevices({ requestAdapter: async () => { throw new Error('unavailable'); } }),
    ['wasm'],
  );
});

test('detects iPhone, iPad, and iPadOS Safari desktop-mode user agents', () => {
  assert.equal(isIosDevice({ userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X)' }), true);
  assert.equal(isIosDevice({ userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', platform: 'MacIntel', maxTouchPoints: 5 }), true);
  assert.equal(isIosDevice({ userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)', platform: 'Win32', maxTouchPoints: 0 }), false);
});

test('applies Variant A: iOS Auto chooses WASM q8, desktop Auto chooses WebGPU, explicit preferences override', async () => {
  const f16Gpu = {
    requestAdapter: async () => ({
      features: { has: (name) => name === 'shader-f16' },
    }),
  };

  assert.deepEqual(await probeWebGpuCapabilities(f16Gpu), { available: true, hasShaderF16: true });

  // iOS Auto -> WASM
  assert.deepEqual(
    await resolveInferencePlan(f16Gpu, { preference: 'auto', isIos: true }),
    { devices: ['wasm'], hasShaderF16: false, isIos: true },
  );

  // iOS explicit WebGPU override -> WebGPU with shader-f16 + WASM fallback
  assert.deepEqual(
    await resolveInferencePlan(f16Gpu, { preference: 'webgpu', isIos: true }),
    { devices: ['webgpu', 'wasm'], hasShaderF16: true, isIos: true },
  );

  // Desktop Auto -> WebGPU with shader-f16 + WASM fallback
  assert.deepEqual(
    await resolveInferencePlan(f16Gpu, { preference: 'auto', isIos: false }),
    { devices: ['webgpu', 'wasm'], hasShaderF16: true, isIos: false },
  );

  // Desktop explicit WASM override -> WASM only
  assert.deepEqual(
    await resolveInferencePlan(f16Gpu, { preference: 'wasm', isIos: false }),
    { devices: ['wasm'], hasShaderF16: false, isIos: false },
  );
});
