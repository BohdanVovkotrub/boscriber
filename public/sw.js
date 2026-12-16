const SW_BUILD_VERSION = '__SW_BUILD_VERSION__';
const SHELL_CACHE_PREFIX = 'whisper-web-shell-';
const MANIFEST_URL = '/offline-manifest.json';

async function loadOfflineManifest() {
  const response = await fetch(MANIFEST_URL, { cache: 'no-store' });
  if (!response.ok) {
    throw new Error(`Offline manifest unavailable (${response.status})`);
  }
  const manifest = await response.json();
  if (!manifest || typeof manifest.version !== 'string' || !Array.isArray(manifest.assets)) {
    throw new Error('Offline manifest has an invalid structure');
  }
  return manifest;
}

async function getLatestShellCacheName() {
  if (SW_BUILD_VERSION && SW_BUILD_VERSION !== '__SW_BUILD_VERSION__') {
    return `${SHELL_CACHE_PREFIX}${SW_BUILD_VERSION}`;
  }
  const keys = await caches.keys();
  const shellCaches = keys.filter((key) => key.startsWith(SHELL_CACHE_PREFIX));
  return shellCaches[shellCaches.length - 1] ?? `${SHELL_CACHE_PREFIX}fallback`;
}

async function matchCachedResource(cache, request, pathname) {
  return (
    (await cache.match(request)) ||
    (await cache.match(pathname, { ignoreSearch: true })) ||
    (await caches.match(pathname, { ignoreSearch: true }))
  );
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    (async () => {
      try {
        const manifest = await loadOfflineManifest();
        const cacheName = `${SHELL_CACHE_PREFIX}${manifest.version}`;
        const cache = await caches.open(cacheName);
        await cache.addAll(manifest.assets);
      } catch {
        // In dev mode offline-manifest.json may not exist; still allow activation cleanly.
      }
      await self.skipWaiting();
    })(),
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    (async () => {
      let activeCacheName = null;
      try {
        const manifest = await loadOfflineManifest();
        activeCacheName = `${SHELL_CACHE_PREFIX}${manifest.version}`;
      } catch {
        activeCacheName = await getLatestShellCacheName();
      }

      const keys = await caches.keys();
      await Promise.all(
        keys
          .filter((key) => key.startsWith(SHELL_CACHE_PREFIX) && key !== activeCacheName)
          .map((key) => caches.delete(key)),
      );
      await self.clients.claim();
    })(),
  );
});

self.addEventListener('fetch', (event) => {
  const { request } = event;
  if (request.method !== 'GET') return;

  const url = new URL(request.url);
  // Never intercept cross-origin requests (e.g. Hugging Face model weights cached by Transformers.js).
  if (url.origin !== self.location.origin) return;
  if (url.pathname === '/sw.js' || url.pathname === MANIFEST_URL) return;
  // Never intercept Range requests or OPFS-cached WebGPU model weights (Cache.put rejects HTTP 206).
  if (request.headers.has('range') || url.pathname.startsWith('/wgpu-models/')) return;

  const isNavigation = request.mode === 'navigate';
  const isConfig = url.pathname.startsWith('/config/');

  if (isNavigation || isConfig) {
    event.respondWith(
      (async () => {
        const cacheName = await getLatestShellCacheName();
        const cache = await caches.open(cacheName);
        try {
          const networkResponse = await fetch(request);
          if (networkResponse && networkResponse.ok) {
            await cache.put(url.pathname, networkResponse.clone());
          }
          return networkResponse;
        } catch {
          const cached = await matchCachedResource(cache, request, url.pathname);
          if (cached) return cached;
          if (isNavigation) {
            const indexFallback =
              (await matchCachedResource(cache, '/index.html', '/index.html')) ||
              (await matchCachedResource(cache, '/', '/'));
            if (indexFallback) return indexFallback;
          }
          return new Response(
            'Офлайн-ресурс відсутній у кеші. Підключіться до мережі й оновіть сторінку.',
            {
              status: 503,
              statusText: 'Service Unavailable',
              headers: { 'Content-Type': 'text/plain; charset=utf-8' },
            },
          );
        }
      })(),
    );
    return;
  }

  event.respondWith(
    (async () => {
      const cacheName = await getLatestShellCacheName();
      const cache = await caches.open(cacheName);
      const cached = await matchCachedResource(cache, request, url.pathname);
      if (cached) return cached;

      try {
        const networkResponse = await fetch(request);
        if (networkResponse && networkResponse.ok) {
          await cache.put(url.pathname, networkResponse.clone());
        }
        return networkResponse;
      } catch {
        return new Response(
          'Офлайн-ресурс відсутній у кеші. Підключіться до мережі й оновіть сторінку.',
          {
            status: 503,
            statusText: 'Service Unavailable',
            headers: { 'Content-Type': 'text/plain; charset=utf-8' },
          },
        );
      }
    })(),
  );
});
