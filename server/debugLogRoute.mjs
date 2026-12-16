import { mkdir, writeFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';

export const DEFAULT_DEBUG_LOG_MAX_BYTES = 262_144; // 256 KiB

function sanitizeTag(raw) {
  const clean = String(raw ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 24);
  return clean || 'device';
}

function formatUtcStamp(date = new Date()) {
  const pad = (n) => String(n).padStart(2, '0');
  return [
    date.getUTCFullYear(),
    pad(date.getUTCMonth() + 1),
    pad(date.getUTCDate()),
    '-',
    pad(date.getUTCHours()),
    pad(date.getUTCMinutes()),
    pad(date.getUTCSeconds()),
  ].join('');
}

/**
 * Validates and persists a manually uploaded diagnostic log into the configured
 * gitignored directory inside the project root.
 */
export async function saveUploadedDebugLog(
  projectRoot,
  debugLogsConfig,
  payload = {},
  now = new Date(),
) {
  if (!debugLogsConfig || debugLogsConfig.enabled !== true) {
    const err = new Error('Завантаження діагностичних логів вимкнено в конфігурації сервера.');
    err.statusCode = 404;
    throw err;
  }

  const dirSetting = typeof debugLogsConfig.dir === 'string' && debugLogsConfig.dir.trim()
    ? debugLogsConfig.dir.trim()
    : 'logs';
  const rootResolved = resolve(projectRoot);
  const targetDir = resolve(rootResolved, dirSetting);
  if (targetDir === rootResolved || !targetDir.startsWith(rootResolved + sep)) {
    const err = new Error('Папка для логів має знаходитися всередині директорії проєкту.');
    err.statusCode = 500;
    throw err;
  }

  const rawText = typeof payload?.logText === 'string' ? payload.logText.trim() : '';
  if (!rawText) {
    const err = new Error('Журнал порожній — немає даних для збереження.');
    err.statusCode = 400;
    throw err;
  }

  const maxBytes =
    typeof debugLogsConfig.maxBytes === 'number' && debugLogsConfig.maxBytes > 0
      ? Math.floor(debugLogsConfig.maxBytes)
      : DEFAULT_DEBUG_LOG_MAX_BYTES;
  const rawByteLength = Buffer.byteLength(rawText, 'utf8');
  if (rawByteLength > maxBytes) {
    const err = new Error(`Розмір журналу перевищує ліміт (${maxBytes} Б).`);
    err.statusCode = 413;
    throw err;
  }

  const tag = sanitizeTag(payload?.platform ?? payload?.device);
  const randomSuffix = Math.random().toString(36).slice(2, 6);
  const filename = `debug-${formatUtcStamp(now)}-${tag}-${randomSuffix}.log`;
  const filePath = resolve(targetDir, filename);
  if (!filePath.startsWith(targetDir + sep)) {
    const err = new Error('Некоректне ім’я файлу журналу.');
    err.statusCode = 400;
    throw err;
  }

  const headerLines = [
    `# Whisper Web Diagnostic Log`,
    `# Received: ${now.toISOString()}`,
    `# Platform: ${tag}`,
    ...(typeof payload?.deviceSummary === 'string' && payload.deviceSummary.trim()
      ? [`# Device: ${payload.deviceSummary.trim().slice(0, 140)}`]
      : []),
    ...(typeof payload?.userAgent === 'string' && payload.userAgent.trim()
      ? [`# User-Agent: ${payload.userAgent.trim().slice(0, 240)}`]
      : []),
    '',
  ];
  const fullContent = `${headerLines.join('\n')}${rawText}\n`;

  await mkdir(targetDir, { recursive: true });
  await writeFile(filePath, fullContent, 'utf8');

  return {
    filename,
    relativePath: `${dirSetting}/${filename}`,
    bytes: Buffer.byteLength(fullContent, 'utf8'),
  };
}
