import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import { shouldUseWgpuWhisperRunner } from '../src/features/transcription/wgpu/wgpuWhisperPlan.js';
import { resolveWgpuModelFilePath } from '../server/wgpuModelsRoute.mjs';

test('shouldUseWgpuWhisperRunner routes unified Large-v3 Turbo to MWEX on mobile auto and explicit mwex-gpu on desktop', () => {
  const turboModel = {
    id: 'whisper-large-v3-turbo',
    wgpuProfile: {
      platforms: ['ios', 'android', 'desktop'],
      modelId: 'whisper-large-v3-turbo',
      baseUrl: '/wgpu-models/whisper-large-v3-turbo-q8_0-q8_0emb',
    },
  };
  const smallModel = { id: 'whisper-small-multilingual' };

  // Mobile 'auto' routes to MWEX (GPU)
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'ios', mode: 'file', devicePreference: 'auto', webgpuAvailable: true }),
    true,
  );
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'android', mode: 'file', devicePreference: 'auto', webgpuAvailable: true }),
    true,
  );
  // Desktop 'auto' stays on ONNX WebGPU; explicit 'mwex-gpu' engages MWEX on Desktop too
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'desktop', mode: 'file', devicePreference: 'auto', webgpuAvailable: true }),
    false,
  );
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'desktop', mode: 'file', devicePreference: 'mwex-gpu', webgpuAvailable: true }),
    true,
  );
  // Explicit ONNX overrides ('webgpu' or 'wasm') bypass MWEX
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'desktop', mode: 'file', devicePreference: 'webgpu', webgpuAvailable: true }),
    false,
  );
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'desktop', mode: 'file', devicePreference: 'wasm', webgpuAvailable: true }),
    false,
  );
  // Live mode, missing WebGPU, or models without wgpuProfile stay on ONNX
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'ios', mode: 'live', devicePreference: 'mwex-gpu', webgpuAvailable: true }),
    false,
  );
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: turboModel, platform: 'ios', mode: 'file', devicePreference: 'mwex-gpu', webgpuAvailable: false }),
    false,
  );
  assert.equal(
    shouldUseWgpuWhisperRunner({ model: smallModel, platform: 'ios', mode: 'file', devicePreference: 'mwex-gpu', webgpuAvailable: true }),
    false,
  );
});

test('resolveWgpuModelFilePath enforces directory boundary, enabled flag, and extension allowlist', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'whisper-wgpu-route-'));
  const modelsDir = path.join(tmpRoot, 'wgpu-models', 'turbo');
  fs.mkdirSync(modelsDir, { recursive: true });
  fs.writeFileSync(path.join(modelsDir, 'manifest.json'), '{"ok":true}');
  fs.writeFileSync(path.join(modelsDir, 'static.wgpu.bin'), Buffer.alloc(16));
  fs.writeFileSync(path.join(tmpRoot, 'secret.key'), 'PRIVATE');

  const cfg = { enabled: true, dir: 'wgpu-models', route: '/wgpu-models' };
  const okJson = resolveWgpuModelFilePath(tmpRoot, cfg, '/turbo/manifest.json');
  assert.ok(okJson && okJson.size > 0);
  const okBin = resolveWgpuModelFilePath(tmpRoot, cfg, '/turbo/static.wgpu.bin');
  assert.ok(okBin && okBin.size === 16);

  // Path traversal and non-whitelisted extensions MUST be blocked
  assert.equal(resolveWgpuModelFilePath(tmpRoot, cfg, '/../secret.key'), null);
  assert.equal(resolveWgpuModelFilePath(tmpRoot, { ...cfg, enabled: false }, '/turbo/manifest.json'), null);

  fs.rmSync(tmpRoot, { recursive: true, force: true });
});

test('public/config/models.json unifies Large-v3 Turbo with MWEX wgpuProfile and explicit configurable sourceUrl for all models', () => {
  const catalog = JSON.parse(fs.readFileSync(path.resolve('public/config/models.json'), 'utf8'));
  assert.equal(typeof catalog.sourceBaseUrl, 'string');
  assert.ok(catalog.sourceBaseUrl.startsWith('https://'));
  for (const m of catalog.models) {
    assert.equal(typeof m.sourceUrl, 'string', `Model ${m.id} missing explicit sourceUrl`);
    assert.ok(m.sourceUrl.startsWith('https://') || m.sourceUrl.startsWith('/'));
  }
  const turbo = catalog.models.find((m) => m.id === 'whisper-large-v3-turbo');
  assert.ok(turbo, 'unified whisper-large-v3-turbo must exist');
  assert.ok(turbo.wgpuProfile, 'whisper-large-v3-turbo must define MWEX wgpuProfile');
  assert.equal(
    turbo.wgpuProfile.baseUrl,
    'https://huggingface.co/bohdanvovkotrub/whisper-large-v3-turbo-mwex-q8/resolve/main',
    'MWEX weights should load from the public Hugging Face model repository',
  );
  assert.deepEqual(turbo.wgpuProfile.platforms, ['ios', 'android', 'desktop']);
  assert.equal(
    catalog.models.find((m) => m.id === 'whisper-large-v3-turbo-wgpu'),
    undefined,
    'duplicate whisper-large-v3-turbo-wgpu must not exist',
  );
});
