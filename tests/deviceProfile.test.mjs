import assert from 'node:assert/strict';
import test from 'node:test';
import {
  detectDeviceProfile,
  isAndroidDevice,
  isModelRiskyForProfile,
} from '../src/features/device/deviceProfile.js';

test('profiles iOS as constrained with Energy Live VAD default and marks desktop models risky', async () => {
  const profile = await detectDeviceProfile({
    nav: {
      userAgent: 'Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X)',
      mediaDevices: { getUserMedia: async () => ({}) },
    },
    gpu: {
      requestAdapter: async () => ({
        features: { has: (name) => name === 'shader-f16' },
        limits: { maxBufferSize: 268435456, maxStorageBufferBindingSize: 134217728 },
      }),
    },
    isSecureContext: true,
  });

  assert.equal(profile.platform, 'ios');
  assert.equal(profile.memoryTier, 'constrained');
  assert.equal(profile.defaultLiveVadEngine, 'energy');
  assert.deepEqual(profile.availableDevicePreferences, ['auto', 'webgpu', 'wasm']);
  assert.equal(profile.canUseMicrophone, true);
  assert.equal(isModelRiskyForProfile({ recommendedDevice: 'desktop' }, profile), true);
  assert.equal(isModelRiskyForProfile({ recommendedDevice: 'mobile' }, profile), false);
});

test('adapts Android Live VAD default based on deviceMemory tier', async () => {
  assert.equal(isAndroidDevice({ userAgent: 'Mozilla/5.0 (Linux; Android 16; SM-S911B)' }), true);

  const flagshipAndroid = await detectDeviceProfile({
    nav: {
      userAgent: 'Mozilla/5.0 (Linux; Android 16; SM-S911B)',
      deviceMemory: 8,
      mediaDevices: { getUserMedia: async () => ({}) },
    },
    gpu: null,
    isSecureContext: true,
  });
  assert.equal(flagshipAndroid.platform, 'android');
  assert.equal(flagshipAndroid.memoryTier, 'standard');
  assert.equal(flagshipAndroid.defaultLiveVadEngine, 'silero');
  assert.deepEqual(flagshipAndroid.availableDevicePreferences, ['auto', 'wasm']);

  const lowRamAndroid = await detectDeviceProfile({
    nav: {
      userAgent: 'Mozilla/5.0 (Linux; Android 13; BudgetPhone)',
      deviceMemory: 4,
    },
    gpu: null,
    isSecureContext: false,
  });
  assert.equal(lowRamAndroid.memoryTier, 'constrained');
  assert.equal(lowRamAndroid.defaultLiveVadEngine, 'energy');
  assert.equal(lowRamAndroid.canUseMicrophone, false);
});

test('profiles desktop with WebGPU limits and does not flag desktop models as risky', async () => {
  const desktop = await detectDeviceProfile({
    nav: {
      userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)',
      deviceMemory: 8,
      hardwareConcurrency: 12,
      mediaDevices: { getUserMedia: async () => ({}) },
    },
    gpu: {
      requestAdapter: async () => ({
        features: { has: (name) => name === 'shader-f16' },
        limits: { maxBufferSize: 2147483648, maxStorageBufferBindingSize: 1073741824 },
      }),
    },
    isSecureContext: true,
  });

  assert.equal(desktop.platform, 'desktop');
  assert.equal(desktop.memoryTier, 'desktop');
  assert.equal(desktop.defaultLiveVadEngine, 'silero');
  assert.equal(desktop.webgpu.hasShaderF16, true);
  assert.equal(isModelRiskyForProfile({ recommendedDevice: 'desktop' }, desktop), false);
});
