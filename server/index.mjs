import { existsSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:https';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import { loadPublicCaCertificate, loadServerConfig } from './caCertRoute.mjs';
import { saveUploadedDebugLog } from './debugLogRoute.mjs';
import { createWgpuModelsHandler } from './wgpuModelsRoute.mjs';

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const config = await loadServerConfig(projectRoot);
const buildDirectory = resolve(projectRoot, 'dist');

let tlsOptions;

try {
  const [key, cert] = await Promise.all([
    readFile(resolve(projectRoot, config.tls.keyPath)),
    readFile(resolve(projectRoot, config.tls.certPath)),
  ]);
  tlsOptions = { key, cert };
} catch {
  console.error('TLS-сертифікати не знайдені. Запустіть scripts/create-local-ssl.bat.');
  process.exit(1);
}

let publicCaCertificate = null;
try {
  publicCaCertificate = await loadPublicCaCertificate(projectRoot, config.tls);
} catch (error) {
  console.warn(
    'Не вдалося підготувати публічний rootCA.crt для роздачі:',
    error instanceof Error ? error.message : String(error),
  );
}

const app = express();
app.disable('x-powered-by');
app.use((_request, response, next) => {
  response.setHeader('X-Content-Type-Options', 'nosniff');
  response.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  response.setHeader('X-Frame-Options', 'DENY');
  response.setHeader('Permissions-Policy', 'microphone=(self), camera=(), geolocation=()');
  next();
});

app.get('/certs/rootCA.crt', (_request, response) => {
  if (!publicCaCertificate) {
    response.status(404).end();
    return;
  }
  response.setHeader('Content-Type', 'application/x-x509-ca-cert');
  response.setHeader('Content-Disposition', 'inline; filename="whisper-web-rootCA.crt"');
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  response.send(publicCaCertificate);
});

app.post('/api/debug-logs', express.json({ limit: '256kb' }), async (request, response) => {
  response.setHeader('Cache-Control', 'no-store');
  response.setHeader('X-Content-Type-Options', 'nosniff');
  try {
    const saved = await saveUploadedDebugLog(projectRoot, config.debugLogs, request.body);
    console.log(`Збережено діагностичний лог: ${saved.relativePath} (${saved.bytes} Б).`);
    response.status(200).json({ ok: true, filename: saved.filename, bytes: saved.bytes });
  } catch (error) {
    const statusCode =
      error && typeof error === 'object' && 'statusCode' in error && typeof error.statusCode === 'number'
        ? error.statusCode
        : 500;
    response.status(statusCode).json({
      ok: false,
      error: error instanceof Error ? error.message : 'Не вдалося зберегти лог.',
    });
  }
});

const wgpuRoute = config.wgpuModels?.route || '/wgpu-models';
if (config.wgpuModels?.enabled !== false) {
  app.use(wgpuRoute, createWgpuModelsHandler(projectRoot, config.wgpuModels));
}

app.use(express.static(buildDirectory, { index: 'index.html' }));

const notFoundPage = resolve(buildDirectory, '404.html');
app.use((_request, response) => {
  response.status(404);
  if (existsSync(notFoundPage)) {
    response.sendFile(notFoundPage);
    return;
  }
  response.type('text/plain; charset=utf-8').send('404 — Сторінку не знайдено');
});

createServer(tlsOptions, app).listen(config.port, config.host, () => {
  console.log(`Whisper Web працює на HTTPS-порті ${config.port}.`);
  console.log('Відкрийте застосунок за LAN-адресою цього комп’ютера.');
  if (publicCaCertificate) {
    console.log('Локальна роздача публічного rootCA.crt увімкнена (/certs/rootCA.crt).');
  }
  if (config.debugLogs?.enabled) {
    console.log(`Прийом діагностичних логів увімкнено (POST /api/debug-logs -> ${config.debugLogs.dir ?? 'logs'}/).`);
  }
  if (config.wgpuModels?.enabled !== false) {
    console.log(`Роздача локальних WebGPU-моделей увімкнена (${wgpuRoute} -> ${config.wgpuModels?.dir ?? 'temp/wgpu-models'}).`);
  }
});
