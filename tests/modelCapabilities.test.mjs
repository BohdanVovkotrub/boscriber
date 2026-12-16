import test from 'node:test';
import assert from 'node:assert/strict';

import {
  APPLE_SYSTEM_MODEL_ID,
  APPLE_SYSTEM_MODEL_LABEL,
  MWEX_ENGINE_NAME,
  filterLanguagesForModel,
  formatModelListOptionLabel,
  isAppleSystemModelId,
  resolveModelCapabilities,
} from '../src/features/models/modelCapabilities.js';

const TURBO_MODEL = {
  id: 'whisper-large-v3-turbo',
  label: 'Large-v3 Turbo · 809M · MWEX / ONNX',
  recommendedDevice: 'mobile',
  wgpuProfile: {
    platforms: ['ios', 'android', 'desktop'],
    modelId: 'whisper-large-v3-turbo',
    baseUrl: '/wgpu-models/whisper-large-v3-turbo-q8_0-q8_0emb',
  },
};

const SMALL_MODEL = {
  id: 'whisper-small-multilingual',
  label: 'Small · ~244M · вища точність',
  recommendedDevice: 'mobile',
};

const MEDIUM_MODEL = {
  id: 'whisper-medium-multilingual',
  label: 'Medium · ~769M · висока точність',
  recommendedDevice: 'desktop',
};

test('resolveModelCapabilities routes unified Large-v3 Turbo to MWEX (GPU) on iOS auto and disables unsupported options', () => {
  const caps = resolveModelCapabilities({
    model: TURBO_MODEL,
    platform: 'ios',
    webgpuAvailable: true,
    devicePreference: 'auto',
  });

  assert.equal(MWEX_ENGINE_NAME, 'MWEX');
  assert.equal(caps.isAppleSystem, false);
  assert.equal(caps.isMwexActive, true);
  assert.equal(caps.effectiveCompute, 'mwex-gpu');
  assert.equal(caps.supportsFile, true);
  assert.equal(caps.supportsLive, false);
  assert.equal(caps.supportsAutoLanguage, true);
  assert.equal(caps.desktopOnlyOnMobile, false);

  const byId = Object.fromEntries(caps.computeOptions.map((o) => [o.id, o]));
  assert.equal(byId.auto.enabled, true);
  assert.equal(byId['mwex-gpu'].enabled, true);
  assert.equal(byId['mwex-gpu'].label, 'MWEX (GPU)');
  assert.equal(byId.webgpu.enabled, false);
  assert.equal(byId.wasm.enabled, false);
  assert.equal(byId['system-apple'].enabled, false);

  const depthById = Object.fromEntries(caps.analysisDepthOptions.map((o) => [o.id, o]));
  assert.equal(depthById.standard.enabled, true);
  assert.equal(depthById.accurate.enabled, false);

  const vadById = Object.fromEntries(caps.vadOptions.map((o) => [o.id, o]));
  assert.equal(vadById.auto.enabled, true);
  assert.equal(vadById.energy.enabled, true);
  assert.equal(vadById.silero.enabled, false);
  assert.equal(vadById['system-apple'].enabled, false);
});

test('resolveModelCapabilities lets Desktop choose between ONNX (auto) and MWEX (GPU) for Large-v3 Turbo', () => {
  const autoCaps = resolveModelCapabilities({
    model: TURBO_MODEL,
    platform: 'desktop',
    webgpuAvailable: true,
    devicePreference: 'auto',
  });
  assert.equal(autoCaps.isMwexActive, false);
  assert.equal(autoCaps.effectiveCompute, 'webgpu');
  assert.equal(autoCaps.supportsFile, true);
  assert.equal(autoCaps.supportsLive, true);
  assert.equal(autoCaps.computeOptions.find((o) => o.id === 'mwex-gpu')?.enabled, true);
  assert.equal(autoCaps.computeOptions.find((o) => o.id === 'webgpu')?.enabled, true);
  assert.equal(autoCaps.computeOptions.find((o) => o.id === 'wasm')?.enabled, true);
  assert.equal(autoCaps.analysisDepthOptions.find((o) => o.id === 'accurate')?.enabled, true);

  const mwexCaps = resolveModelCapabilities({
    model: TURBO_MODEL,
    platform: 'desktop',
    webgpuAvailable: true,
    devicePreference: 'mwex-gpu',
  });
  assert.equal(mwexCaps.isMwexActive, true);
  assert.equal(mwexCaps.effectiveCompute, 'mwex-gpu');
  assert.equal(mwexCaps.supportsFile, true);
  assert.equal(mwexCaps.supportsLive, false);
  assert.equal(mwexCaps.analysisDepthOptions.find((o) => o.id === 'accurate')?.enabled, false);
});

test('resolveModelCapabilities handles Apple System Speech as mic-only model without Auto language', () => {
  assert.equal(isAppleSystemModelId(APPLE_SYSTEM_MODEL_ID), true);
  assert.equal(isAppleSystemModelId('whisper-small-multilingual'), false);

  const iosCaps = resolveModelCapabilities({
    modelId: APPLE_SYSTEM_MODEL_ID,
    platform: 'ios',
    systemSpeechSupported: true,
  });
  assert.equal(iosCaps.isAppleSystem, true);
  assert.equal(iosCaps.effectiveCompute, 'system-apple');
  assert.equal(iosCaps.supportsFile, false);
  assert.equal(iosCaps.supportsLive, true);
  assert.equal(iosCaps.supportsAutoLanguage, false);
  assert.equal(iosCaps.computeOptions.find((o) => o.id === 'system-apple')?.enabled, true);
  assert.equal(iosCaps.computeOptions.find((o) => o.id === 'mwex-gpu')?.enabled, false);
  assert.equal(iosCaps.vadOptions.find((o) => o.id === 'system-apple')?.enabled, true);
  assert.equal(iosCaps.vadOptions.find((o) => o.id === 'silero')?.enabled, false);

  const nonAppleCaps = resolveModelCapabilities({
    modelId: APPLE_SYSTEM_MODEL_ID,
    platform: 'desktop',
    systemSpeechSupported: false,
  });
  assert.equal(nonAppleCaps.effectiveCompute, 'unavailable');
  assert.equal(nonAppleCaps.supportsLive, false);
  assert.equal(nonAppleCaps.supportsFile, false);
});

test('resolveModelCapabilities marks Small mobile-capable and Medium desktop-only on mobile', () => {
  const smallIos = resolveModelCapabilities({
    model: SMALL_MODEL,
    platform: 'ios',
    webgpuAvailable: true,
    devicePreference: 'auto',
  });
  assert.equal(smallIos.desktopOnlyOnMobile, false);
  assert.equal(smallIos.supportsFile, true);
  assert.equal(smallIos.supportsLive, true);
  assert.equal(smallIos.computeOptions.find((o) => o.id === 'mwex-gpu')?.enabled, false);
  assert.equal(smallIos.computeOptions.find((o) => o.id === 'webgpu')?.enabled, true);

  const mediumIos = resolveModelCapabilities({
    model: MEDIUM_MODEL,
    platform: 'ios',
    webgpuAvailable: true,
    devicePreference: 'auto',
  });
  assert.equal(mediumIos.desktopOnlyOnMobile, true);
});

test('formatModelListOptionLabel uses download/cached badges and avoids scary labels', () => {
  const uncached = formatModelListOptionLabel({
    label: SMALL_MODEL.label,
    cached: false,
    desktopOnly: false,
  });
  assert.equal(uncached, '↓ Small');
  assert.equal(/важка/i.test(uncached), false);

  const cached = formatModelListOptionLabel({
    label: TURBO_MODEL.label,
    cached: true,
    desktopOnly: false,
  });
  assert.equal(cached, '✓ Large-v3 Turbo');

  const desktopOnly = formatModelListOptionLabel({
    label: MEDIUM_MODEL.label,
    cached: false,
    desktopOnly: true,
  });
  assert.equal(desktopOnly, '↓ Medium · для ПК');
  assert.equal(/важка/i.test(desktopOnly), false);

  assert.equal(
    formatModelListOptionLabel({
      label: APPLE_SYSTEM_MODEL_LABEL,
      isAppleSystem: true,
      systemSpeechSupported: true,
    }),
    `✓ ${APPLE_SYSTEM_MODEL_LABEL}`,
  );
  assert.equal(
    formatModelListOptionLabel({
      label: APPLE_SYSTEM_MODEL_LABEL,
      isAppleSystem: true,
      systemSpeechSupported: false,
    }),
    `${APPLE_SYSTEM_MODEL_LABEL} · лише Apple`,
  );
});

test('filterLanguagesForModel removes Auto for Apple System and respects supportedLanguageIds', () => {
  const languages = [
    { id: 'auto', label: 'Автоматично' },
    { id: 'uk', label: 'Українська' },
    { id: 'en', label: 'Англійська' },
    { id: 'de', label: 'Німецька' },
  ];

  const appleCaps = resolveModelCapabilities({
    modelId: APPLE_SYSTEM_MODEL_ID,
    platform: 'ios',
    systemSpeechSupported: true,
  });
  assert.deepEqual(
    filterLanguagesForModel(languages, appleCaps).map((l) => l.id),
    ['uk', 'en', 'de'],
  );

  const customCaps = resolveModelCapabilities({
    model: { ...SMALL_MODEL, supportedLanguages: ['uk', 'en'] },
    platform: 'desktop',
  });
  assert.deepEqual(
    filterLanguagesForModel(languages, customCaps).map((l) => l.id),
    ['auto', 'uk', 'en'],
  );
});
