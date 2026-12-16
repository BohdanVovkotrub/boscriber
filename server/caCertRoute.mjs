import { readFile } from 'node:fs/promises';
import { extname, resolve, sep } from 'node:path';

const ALLOWED_CERT_EXTENSIONS = new Set(['.crt', '.pem']);
const PRIVATE_KEY_PATTERN = /-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/;
const PUBLIC_CERT_PATTERN = /-----BEGIN CERTIFICATE-----/;

/**
 * Loads server.config.json and merges optional gitignored server.local.config.json overrides.
 */
export async function loadServerConfig(projectRoot) {
  const basePath = resolve(projectRoot, 'config/server.config.json');
  const baseConfig = JSON.parse(await readFile(basePath, 'utf8'));
  const localPath = resolve(projectRoot, 'config/server.local.config.json');

  try {
    const localOverride = JSON.parse(await readFile(localPath, 'utf8'));
    return {
      ...baseConfig,
      ...localOverride,
      tls: {
        ...(baseConfig.tls ?? {}),
        ...(localOverride.tls ?? {}),
      },
      debugLogs: {
        ...(baseConfig.debugLogs ?? {}),
        ...(localOverride.debugLogs ?? {}),
      },
      wgpuModels: {
        ...(baseConfig.wgpuModels ?? {}),
        ...(localOverride.wgpuModels ?? {}),
      },
    };
  } catch (error) {
    if (error && typeof error === 'object' && 'code' in error && error.code === 'ENOENT') {
      return baseConfig;
    }
    throw error;
  }
}

/**
 * Resolves and validates the optional public root CA certificate for LAN download.
 * Never exposes anything unless `tls.exposeCaCert === true`, strictly rejects
 * private keys, path traversal, or non-certificate files.
 */
export async function loadPublicCaCertificate(projectRoot, tlsConfig) {
  if (!tlsConfig || tlsConfig.exposeCaCert !== true || typeof tlsConfig.caCertPath !== 'string' || !tlsConfig.caCertPath.trim()) {
    return null;
  }

  const rootResolved = resolve(projectRoot);
  const candidatePath = resolve(rootResolved, tlsConfig.caCertPath);
  if (candidatePath !== rootResolved && !candidatePath.startsWith(rootResolved + sep)) {
    throw new Error('CA certificate path must stay within the project directory.');
  }

  const extension = extname(candidatePath).toLowerCase();
  if (!ALLOWED_CERT_EXTENSIONS.has(extension)) {
    throw new Error('Only public .crt or .pem certificate files may be exposed.');
  }

  const content = await readFile(candidatePath, 'utf8');
  if (PRIVATE_KEY_PATTERN.test(content)) {
    throw new Error('Refusing to expose a file that contains a private key.');
  }
  if (!PUBLIC_CERT_PATTERN.test(content)) {
    throw new Error('Configured CA file does not contain a valid PEM certificate.');
  }

  return Buffer.from(content, 'utf8');
}
