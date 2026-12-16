import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { relative, resolve } from 'node:path';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const projectRoot = fileURLToPath(new URL('.', import.meta.url));
const viteBasePath = process.env.VITE_BASE_PATH || '/';
const basePathPrefix = viteBasePath === '/' ? '' : viteBasePath.replace(/\/+$/, '');
const serverConfig = JSON.parse(
  readFileSync(resolve(projectRoot, 'config/server.config.json'), 'utf8'),
);
const keyPath = resolve(projectRoot, serverConfig.tls.keyPath);
const certPath = resolve(projectRoot, serverConfig.tls.certPath);
const httpsOptions = existsSync(keyPath) && existsSync(certPath)
  ? { key: readFileSync(keyPath), cert: readFileSync(certPath) }
  : undefined;

function copyVadRuntimeAssets() {
  const source = resolve(projectRoot, 'node_modules/@ricky0123/vad-web/dist');
  const ortSource = resolve(projectRoot, 'node_modules/onnxruntime-web/dist');
  const destination = resolve(projectRoot, 'public/vendor/vad');
  return {
    name: 'copy-local-vad-runtime',
    configureServer() {
      mkdirSync(destination, { recursive: true });
      copyVadFiles(source, ortSource, destination);
    },
    buildStart() {
      mkdirSync(destination, { recursive: true });
      copyVadFiles(source, ortSource, destination);
    },
  };
}

function copyVadFiles(source: string, ortSource: string, destination: string) {
  for (const file of [
    'silero_vad_legacy.onnx',
    'vad.worklet.bundle.min.js',
  ]) {
    copyFileSync(resolve(source, file), resolve(destination, file));
  }
  for (const file of [
    'ort-wasm-simd-threaded.mjs',
    'ort-wasm-simd-threaded.wasm',
    'ort-wasm-simd-threaded.asyncify.mjs',
    'ort-wasm-simd-threaded.asyncify.wasm',
    'ort-wasm-simd-threaded.jspi.mjs',
    'ort-wasm-simd-threaded.jspi.wasm',
    'ort-wasm-simd-threaded.jsep.mjs',
    'ort-wasm-simd-threaded.jsep.wasm',
  ]) {
    copyFileSync(resolve(ortSource, file), resolve(destination, file));
  }
}

function collectFilesRecursively(directory: string): string[] {
  const results: string[] = [];
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const fullPath = resolve(directory, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectFilesRecursively(fullPath));
    } else if (entry.isFile()) {
      results.push(fullPath);
    }
  }
  return results;
}

function generateOfflineManifest() {
  const distDirectory = resolve(projectRoot, 'dist');
  const excludedFiles = new Set([
    `${basePathPrefix}/sw.js`,
    `${basePathPrefix}/offline-manifest.json`,
  ]);
  // Keep optional ORT WASM variants on-demand (cached by sw.js on first fetch) to avoid bloating initial shell precache.
  const escapedBasePathPrefix = basePathPrefix.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const onDemandOnlyPattern = new RegExp(
    `^${escapedBasePathPrefix}/vendor/vad/ort-wasm-simd-threaded\\.(asyncify|jsep|jspi)\\.(wasm|mjs)$`,
  );
  return {
    name: 'generate-offline-manifest',
    closeBundle() {
      if (!existsSync(distDirectory)) return;
      const files = collectFilesRecursively(distDirectory)
        .map((fullPath) => {
          const urlPath = `${basePathPrefix}/${relative(distDirectory, fullPath).replace(/\\/g, '/')}`;
          return { fullPath, urlPath };
        })
        .filter(({ urlPath }) => !excludedFiles.has(urlPath) && !onDemandOnlyPattern.test(urlPath))
        .sort((left, right) => left.urlPath.localeCompare(right.urlPath));

      const hash = createHash('sha256');
      for (const file of files) {
        hash.update(`${file.urlPath}\n`);
        hash.update(readFileSync(file.fullPath));
      }

      const version = hash.digest('hex').slice(0, 12);
      const assets = [`${basePathPrefix}/`, ...files.map((file) => file.urlPath)];
      const manifest = {
        version,
        assets,
      };
      writeFileSync(
        resolve(distDirectory, 'offline-manifest.json'),
        `${JSON.stringify(manifest, null, 2)}\n`,
        'utf8',
      );

      const distSwPath = resolve(distDirectory, 'sw.js');
      if (existsSync(distSwPath)) {
        const swSource = readFileSync(distSwPath, 'utf8');
        const stampedSw = swSource.includes('__SW_BUILD_VERSION__')
          ? swSource.replace(/__SW_BUILD_VERSION__/g, version)
          : `// build: ${version}\n${swSource}`;
        writeFileSync(distSwPath, stampedSw, 'utf8');
      }
    },
  };
}

export default defineConfig({
  base: viteBasePath,
  plugins: [react(), copyVadRuntimeAssets(), generateOfflineManifest()],
  server: {
    host: serverConfig.host,
    port: serverConfig.port,
    strictPort: true,
    https: httpsOptions,
  },
  preview: {
    host: serverConfig.host,
    port: serverConfig.previewPort,
    strictPort: true,
  },
});
