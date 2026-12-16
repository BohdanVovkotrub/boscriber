export const TRANSFORMERS_CACHE_NAME: string;

export function emptyAndDeleteCache(
  cacheStorage: Partial<Pick<CacheStorage, 'open' | 'delete'>> | null | undefined,
  cacheName: string,
): Promise<{ deleted: boolean; deletedEntries: number }>;

export function clearBrowserModelCaches(
  cacheStorage?: Partial<Pick<CacheStorage, 'keys' | 'open' | 'delete'>> | null,
): Promise<{ supported: boolean; deletedCaches: string[]; deletedEntries: number }>;

export function purgeModelRepositoryFromCache(
  repository: string,
  cacheStorage?: Partial<Pick<CacheStorage, 'has' | 'open'>> | null,
): Promise<{ supported: boolean; deletedEntries: number }>;

export function cleanupIncompleteCachedModels(
  models?: Array<{ id: string; repository: string }>,
  cacheStorage?: Partial<Pick<CacheStorage, 'has' | 'open'>> | null,
): Promise<{ supported: boolean; cleanedModelIds: string[]; deletedEntries: number }>;
