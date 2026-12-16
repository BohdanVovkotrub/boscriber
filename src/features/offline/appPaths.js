/** Normalizes a Vite app base path to a leading and trailing slash. */
export function normalizeAppBasePath(basePath = '/') {
  const value = typeof basePath === 'string' && basePath.trim() ? basePath.trim() : '/';
  const withLeadingSlash = value.startsWith('/') ? value : `/${value}`;
  return withLeadingSlash.endsWith('/') ? withLeadingSlash : `${withLeadingSlash}/`;
}

/** Resolves an app-local path beneath the configured Vite base path. */
export function resolveAppPath(path, basePath = '/') {
  const cleanPath = String(path ?? '').replace(/^\/+/, '');
  return `${normalizeAppBasePath(basePath)}${cleanPath}`;
}