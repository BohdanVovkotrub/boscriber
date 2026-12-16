import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import test from 'node:test';

test('production build emits sw.js and offline-manifest.json with app shell and local VAD assets', () => {
  const swUrl = new URL('../dist/sw.js', import.meta.url);
  const manifestUrl = new URL('../dist/offline-manifest.json', import.meta.url);

  assert.equal(existsSync(swUrl), true, 'dist/sw.js should exist');
  assert.equal(existsSync(manifestUrl), true, 'dist/offline-manifest.json should exist');

  const manifest = JSON.parse(readFileSync(manifestUrl, 'utf8'));
  const swSource = readFileSync(swUrl, 'utf8');
  const configuredBasePath = process.env.VITE_BASE_PATH || '/';
  const basePrefix = configuredBasePath === '/' ? '' : configuredBasePath.replace(/\/+$/, '');
  const appPath = (path) => `${basePrefix}${path}`;
  assert.match(manifest.version, /^[a-f0-9]{12}$/);
  assert.equal(swSource.includes('__SW_BUILD_VERSION__'), false, 'dist/sw.js should have build version stamped');
  assert.equal(swSource.includes(manifest.version), true, 'dist/sw.js should embed the manifest version so browsers detect updates');
  assert.ok(Array.isArray(manifest.assets));

  for (const requiredAsset of [
    appPath('/'),
    appPath('/index.html'),
    appPath('/manifest.webmanifest'),
    appPath('/config/app.config.json'),
    appPath('/config/models.json'),
    appPath('/vendor/vad/silero_vad_legacy.onnx'),
    appPath('/vendor/vad/vad.worklet.bundle.min.js'),
    appPath('/vendor/vad/ort-wasm-simd-threaded.wasm'),
  ]) {
    assert.ok(manifest.assets.includes(requiredAsset), `offline manifest should include ${requiredAsset}`);
  }

  for (const onDemandOnlyAsset of [
    appPath('/vendor/vad/ort-wasm-simd-threaded.jsep.wasm'),
    appPath('/vendor/vad/ort-wasm-simd-threaded.jspi.wasm'),
    appPath('/vendor/vad/ort-wasm-simd-threaded.asyncify.wasm'),
  ]) {
    assert.equal(
      manifest.assets.includes(onDemandOnlyAsset),
      false,
      `${onDemandOnlyAsset} should be cached on demand rather than bloating initial precache`,
    );
  }

  assert.equal(manifest.assets.includes(appPath('/sw.js')), false, 'sw.js must not precache itself');
  assert.equal(
    manifest.assets.includes(appPath('/offline-manifest.json')),
    false,
    'offline-manifest.json must not precache itself',
  );
  const escapedPrefix = basePrefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  assert.ok(manifest.assets.some((asset) => new RegExp(`^${escapedPrefix}/assets/index-.*\\.js$`).test(asset)));
  assert.ok(manifest.assets.some((asset) => new RegExp(`^${escapedPrefix}/assets/asr\\.worker-.*\\.js$`).test(asset)));

  for (const workerName of ['vad.worker', 'whisperEncoder.worker', 'whisperDecoder.worker']) {
    const workerAsset = manifest.assets.find((asset) =>
      new RegExp(`^${escapedPrefix}/assets/${workerName}-.*\\.js$`).test(asset),
    );
    assert.ok(workerAsset, `offline manifest should include ${workerName}`);
    const appAssetPrefix = `${basePrefix}/`;
    const workerSource = readFileSync(
      new URL(`../dist/${workerAsset.slice(appAssetPrefix.length)}`, import.meta.url),
      'utf8',
    );
    assert.ok(
      workerSource.includes(appPath('/vendor/vad/')),
      `${workerName} should use the configured base path for local runtime assets`,
    );
  }
});
