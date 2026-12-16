import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { saveUploadedDebugLog } from '../server/debugLogRoute.mjs';

test('tracked server.config.json disables debug log uploads by default and .gitignore ignores /logs/', () => {
  const config = JSON.parse(readFileSync(new URL('../config/server.config.json', import.meta.url), 'utf8'));
  assert.equal(config.debugLogs.enabled, false);
  assert.equal(config.debugLogs.dir, 'logs');

  const gitignore = readFileSync(new URL('../.gitignore', import.meta.url), 'utf8');
  assert.match(gitignore, /^\/logs\/$/m);
});

test('saveUploadedDebugLog writes sanitized .log file into configured folder when enabled', async () => {
  const tempRoot = mkdtempSync(join(tmpdir(), 'whisper-web-debuglog-'));
  try {
    const result = await saveUploadedDebugLog(
      tempRoot,
      { enabled: true, dir: 'logs', maxBytes: 4096 },
      {
        logText: '2026-12-14 15:00:00.000 (+0.10s) encoder:session-creating mb=298.6',
        platform: 'iOS / Safari',
        deviceSummary: 'iPhone 16e',
      },
      new Date('2026-12-14T15:00:01Z'),
    );

    assert.match(result.filename, /^debug-20261214-150001-ios-safari-[a-z0-9]+\.log$/);
    const saved = readFileSync(join(tempRoot, 'logs', result.filename), 'utf8');
    assert.match(saved, /# Whisper Web Diagnostic Log/);
    assert.match(saved, /# Device: iPhone 16e/);
    assert.match(saved, /encoder:session-creating mb=298.6/);
  } finally {
    rmSync(tempRoot, { recursive: true, force: true });
  }
});

test('saveUploadedDebugLog enforces enabled flag, traversal guard, non-empty check, and size cap', async () => {
  const tempRoot = mkdtempSync(join(tmpdir(), 'whisper-web-debuglog-sec-'));
  try {
    await assert.rejects(
      () => saveUploadedDebugLog(tempRoot, { enabled: false, dir: 'logs' }, { logText: 'hello' }),
      (err) => err?.statusCode === 404,
    );

    await assert.rejects(
      () => saveUploadedDebugLog(tempRoot, { enabled: true, dir: '../outside' }, { logText: 'hello' }),
      (err) => err?.statusCode === 500,
    );

    await assert.rejects(
      () => saveUploadedDebugLog(tempRoot, { enabled: true, dir: 'logs' }, { logText: '   ' }),
      (err) => err?.statusCode === 400,
    );

    await assert.rejects(
      () =>
        saveUploadedDebugLog(
          tempRoot,
          { enabled: true, dir: 'logs', maxBytes: 10 },
          { logText: '0123456789-overflow' },
        ),
      (err) => err?.statusCode === 413,
    );
  } finally {
    rmSync(tempRoot, { recursive: true, force: true });
  }
});
