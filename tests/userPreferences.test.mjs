import assert from 'node:assert/strict';
import test from 'node:test';
import {
  isLowAccuracyModel,
  loadUserPreferences,
  resolveInitialModelId,
  resolveNumBeams,
  saveUserPreferences,
} from '../src/features/models/userPreferences.js';

const MODELS = [
  { id: 'whisper-tiny-multilingual' },
  { id: 'whisper-base-multilingual' },
  { id: 'whisper-small-multilingual' },
  { id: 'whisper-large-v3-turbo' },
];

test('persists and merges user preferences including decodingQuality safely in storage', () => {
  const store = new Map();
  const fakeStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
  };

  assert.deepEqual(loadUserPreferences(fakeStorage), {});
  assert.equal(saveUserPreferences({ modelId: 'whisper-small-multilingual' }, fakeStorage), true);
  assert.equal(
    saveUserPreferences(
      {
        languageId: 'uk',
        decodingQuality: 'accurate',
        liveEngine: 'system',
        systemSpeechNoticeAccepted: true,
      },
      fakeStorage,
    ),
    true,
  );

  assert.deepEqual(loadUserPreferences(fakeStorage), {
    modelId: 'whisper-small-multilingual',
    languageId: 'uk',
    devicePreference: undefined,
    liveVadPreference: undefined,
    decodingQuality: 'accurate',
    liveEngine: 'system',
    systemSpeechNoticeAccepted: true,
  });

  // Switching back to Local Whisper persists cleanly
  assert.equal(saveUserPreferences({ liveEngine: 'whisper' }, fakeStorage), true);
  assert.equal(loadUserPreferences(fakeStorage).liveEngine, 'whisper');

  assert.equal(resolveNumBeams('standard'), 1);
  assert.equal(resolveNumBeams('accurate'), 3);
  assert.equal(resolveNumBeams(undefined), 1);
});

test('selects saved model first, then Large-v3 Turbo on WebGPU desktop, and Small on mobile/CPU', () => {
  assert.equal(
    resolveInitialModelId({
      savedModelId: 'whisper-base-multilingual',
      catalogModels: MODELS,
      defaultModelId: 'whisper-small-multilingual',
      deviceProfile: { platform: 'desktop', availableDevicePreferences: ['auto', 'webgpu', 'wasm'] },
    }),
    'whisper-base-multilingual',
  );

  assert.equal(
    resolveInitialModelId({
      savedModelId: undefined,
      catalogModels: MODELS,
      defaultModelId: 'whisper-small-multilingual',
      deviceProfile: { platform: 'desktop', availableDevicePreferences: ['auto', 'webgpu', 'wasm'] },
    }),
    'whisper-large-v3-turbo',
  );

  assert.equal(
    resolveInitialModelId({
      savedModelId: undefined,
      catalogModels: MODELS,
      defaultModelId: 'whisper-small-multilingual',
      deviceProfile: { platform: 'ios', availableDevicePreferences: ['auto', 'wasm'] },
    }),
    'whisper-small-multilingual',
  );

  assert.equal(
    resolveInitialModelId({
      savedModelId: 'non-existent-model',
      catalogModels: MODELS,
      defaultModelId: 'whisper-small-multilingual',
      deviceProfile: { platform: 'android', availableDevicePreferences: ['auto', 'wasm'] },
    }),
    'whisper-small-multilingual',
  );
});

test('flags only Tiny and Base as low-accuracy models needing an upgrade hint', () => {
  assert.equal(isLowAccuracyModel('whisper-tiny-multilingual'), true);
  assert.equal(isLowAccuracyModel('whisper-base-multilingual'), true);
  assert.equal(isLowAccuracyModel('whisper-small-multilingual'), false);
  assert.equal(isLowAccuracyModel('whisper-large-v3-turbo'), false);
});
