import { createReadStream, existsSync, statSync } from 'node:fs';
import { extname, resolve, sep } from 'node:path';

const ALLOWED_EXTENSIONS = new Set(['.bin', '.json']);
const MIME_TYPES = {
  '.bin': 'application/octet-stream',
  '.json': 'application/json; charset=utf-8',
};

/**
 * Resolves a requested sub-path inside the configured local wgpuModels directory.
 * Strictly blocks path traversal and non-whitelisted extensions.
 */
export function resolveWgpuModelFilePath(projectRoot, wgpuModelsConfig, requestSubPath) {
  if (!wgpuModelsConfig || wgpuModelsConfig.enabled === false) {
    return null;
  }
  const dirConfig = typeof wgpuModelsConfig.dir === 'string' && wgpuModelsConfig.dir.trim()
    ? wgpuModelsConfig.dir.trim()
    : 'temp/wgpu-models';
  const baseDir = resolve(projectRoot, dirConfig);
  const cleanSubPath = decodeURIComponent(String(requestSubPath || '')).replace(/^\/+/, '');
  if (!cleanSubPath || cleanSubPath.includes('\0')) {
    return null;
  }
  const candidate = resolve(baseDir, cleanSubPath);
  if (candidate !== baseDir && !candidate.startsWith(baseDir + sep)) {
    return null;
  }
  const ext = extname(candidate).toLowerCase();
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    return null;
  }
  if (!existsSync(candidate)) {
    return null;
  }
  const stat = statSync(candidate);
  if (!stat.isFile()) {
    return null;
  }
  return { filePath: candidate, size: stat.size, contentType: MIME_TYPES[ext] || 'application/octet-stream' };
}

/**
 * Express handler serving local Zero-ONNX `.wgpu.bin` and `.json` files with HTTP Range support
 * for bounded-RAM OPFS layer-by-layer streaming.
 */
export function createWgpuModelsHandler(projectRoot, wgpuModelsConfig) {
  return (request, response) => {
    let resolved;
    try {
      resolved = resolveWgpuModelFilePath(projectRoot, wgpuModelsConfig, request.path);
    } catch {
      response.status(400).end();
      return;
    }
    if (!resolved) {
      response.status(404).end();
      return;
    }

    const { filePath, size, contentType } = resolved;
    const range = request.headers.range;
    response.setHeader('Content-Type', contentType);
    response.setHeader('Accept-Ranges', 'bytes');
    response.setHeader('X-Content-Type-Options', 'nosniff');
    response.setHeader('Cache-Control', 'public, max-age=3600');

    if (range) {
      const match = /^bytes=(\d+)-(\d*)$/.exec(range);
      if (!match) {
        response.status(416).end();
        return;
      }
      const start = Number(match[1]);
      const end = match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
      if (!Number.isFinite(start) || !Number.isFinite(end) || start >= size || start > end) {
        response.status(416).end();
        return;
      }
      response.status(206);
      response.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
      response.setHeader('Content-Length', String(end - start + 1));
      if (request.method === 'HEAD') {
        response.end();
        return;
      }
      createReadStream(filePath, { start, end }).pipe(response);
      return;
    }

    response.status(200);
    response.setHeader('Content-Length', String(size));
    if (request.method === 'HEAD') {
      response.end();
      return;
    }
    createReadStream(filePath).pipe(response);
  };
}
