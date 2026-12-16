import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { loadPublicCaCertificate, loadServerConfig } from '../server/caCertRoute.mjs';

test('tracked server.config.json keeps exposeCaCert disabled by default for public hosting safety', () => {
  const config = JSON.parse(readFileSync(new URL('../config/server.config.json', import.meta.url), 'utf8'));
  assert.equal(config.tls.exposeCaCert, false);
  assert.equal(config.tls.caCertPath, 'SSL/rootCA.crt');
});

test('exposes only valid public PEM certificates when explicitly enabled and blocks keys or traversal', async () => {
  const tempRoot = mkdtempSync(join(tmpdir(), 'whisper-web-ca-test-'));
  try {
    mkdirSync(join(tempRoot, 'SSL'), { recursive: true });
    writeFileSync(
      join(tempRoot, 'SSL', 'rootCA.crt'),
      '-----BEGIN CERTIFICATE-----\nMIIBTEST\n-----END CERTIFICATE-----\n',
      'utf8',
    );
    writeFileSync(
      join(tempRoot, 'SSL', 'disguised.crt'),
      '-----BEGIN ENCRYPTED PRIVATE KEY-----\nSECRET\n-----END ENCRYPTED PRIVATE KEY-----\n',
      'utf8',
    );
    writeFileSync(
      join(tempRoot, 'SSL', 'server.key'),
      '-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n',
      'utf8',
    );

    // Disabled by default -> returns null.
    assert.equal(
      await loadPublicCaCertificate(tempRoot, { caCertPath: 'SSL/rootCA.crt', exposeCaCert: false }),
      null,
    );

    // Enabled with valid public cert -> returns Buffer.
    const cert = await loadPublicCaCertificate(tempRoot, { caCertPath: 'SSL/rootCA.crt', exposeCaCert: true });
    assert.ok(Buffer.isBuffer(cert));
    assert.match(cert.toString('utf8'), /BEGIN CERTIFICATE/);

    // Rejects private key extension, disguised private key, and path traversal.
    await assert.rejects(
      () => loadPublicCaCertificate(tempRoot, { caCertPath: 'SSL/server.key', exposeCaCert: true }),
      /Only public \.crt or \.pem/,
    );
    await assert.rejects(
      () => loadPublicCaCertificate(tempRoot, { caCertPath: 'SSL/disguised.crt', exposeCaCert: true }),
      /private key/i,
    );
    await assert.rejects(
      () => loadPublicCaCertificate(tempRoot, { caCertPath: '../outside.crt', exposeCaCert: true }),
      /within the project directory/i,
    );
  } finally {
    rmSync(tempRoot, { recursive: true, force: true });
  }
});

test('merges optional server.local.config.json over server.config.json cleanly', async () => {
  const tempRoot = mkdtempSync(join(tmpdir(), 'whisper-web-cfg-test-'));
  try {
    mkdirSync(join(tempRoot, 'config'), { recursive: true });
    writeFileSync(
      join(tempRoot, 'config', 'server.config.json'),
      JSON.stringify({ host: '0.0.0.0', port: 8443, tls: { caCertPath: 'SSL/rootCA.crt', exposeCaCert: false } }),
      'utf8',
    );

    const baseLoaded = await loadServerConfig(tempRoot);
    assert.equal(baseLoaded.tls.exposeCaCert, false);

    writeFileSync(
      join(tempRoot, 'config', 'server.local.config.json'),
      JSON.stringify({ tls: { exposeCaCert: true } }),
      'utf8',
    );
    const mergedLoaded = await loadServerConfig(tempRoot);
    assert.equal(mergedLoaded.tls.exposeCaCert, true);
    assert.equal(mergedLoaded.tls.caCertPath, 'SSL/rootCA.crt');
    assert.equal(mergedLoaded.port, 8443);
  } finally {
    rmSync(tempRoot, { recursive: true, force: true });
  }
});
