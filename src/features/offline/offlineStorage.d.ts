export type OfflineServiceWorkerStatus =
  | 'ready'
  | 'installing'
  | 'unsupported'
  | 'ssl-blocked'
  | 'error';

export interface ServiceWorkerRegistrationResult {
  status: OfflineServiceWorkerStatus;
  message: string;
  registration: ServiceWorkerRegistration | null;
}

export interface StorageSummary {
  supported: boolean;
  usageBytes: number | null;
  quotaBytes: number | null;
  usageLabel: string;
  quotaLabel: string;
  persisted: boolean | null;
  isStandalone: boolean;
}

export interface PendingModelDownload {
  modelId: string;
  repository: string;
  label: string;
  startedAt: number | null;
}

export interface FullResetResult {
  deletedCaches: string[];
  deletedEntries: number;
  deletedOpfsEntries: number;
  unregisteredWorkers: number;
  clearedDatabases: string[];
}

export interface ModelCacheInspection {
  accessible: boolean;
  cachedModelIds: string[];
  offlineReadyModelIds: string[];
  shellAssetsReady: boolean;
  entryCount: number;
  totalCacheEntries: number;
  errorMessage: string | null;
}

export interface ModelAvailabilityState {
  isAvailable: boolean;
  showDownloadButton: boolean;
  statusText: string;
}

export function getModelAvailabilityState(options?: {
  modelReady?: boolean;
  selectedModelCached?: boolean;
  cacheAccessible?: boolean;
  inferenceDevice?: 'webgpu' | 'wasm' | null;
}): ModelAvailabilityState;

export const PENDING_MODEL_DOWNLOAD_KEY: string;
export function markModelDownloadPending(
  entry: { modelId: string; repository: string; label?: string },
  storage?: Pick<Storage, 'setItem'> | null,
): boolean;
export function clearPendingModelDownload(storage?: Pick<Storage, 'removeItem'> | null): void;
export function consumePendingModelDownload(
  storage?: Pick<Storage, 'getItem' | 'removeItem'> | null,
): PendingModelDownload | null;
export function formatStorageBytes(bytes: number): string;
export function isStandalonePwa(win?: Window | null): boolean;
export function classifyServiceWorkerError(error: unknown): {
  status: 'ssl-blocked' | 'error';
  message: string;
};
export function registerOfflineServiceWorker(options?: {
  nav?: Navigator | null;
  isSecureContext?: boolean;
  protocol?: string;
  scriptUrl?: string;
}): Promise<ServiceWorkerRegistrationResult>;
export function getStorageSummary(options?: {
  storage?: StorageManager | null;
  win?: Window | null;
}): Promise<StorageSummary>;
export function requestPersistentStorage(storage?: StorageManager | null): Promise<boolean>;
export function inspectModelCache(
  models?: Array<{ id: string; repository: string; splitMobileProfile?: unknown }>,
  cacheStorage?: CacheStorage | null,
  options?: { platform?: 'ios' | 'android' | 'desktop' | string; devicePreference?: string; webgpuAvailable?: boolean },
): Promise<ModelCacheInspection>;
export function resetAllOfflineStorage(options?: {
  cacheStorage?: CacheStorage | null;
  serviceWorkerContainer?: ServiceWorkerContainer | null;
  localStorageRef?: Storage | null;
  sessionStorageRef?: Storage | null;
  indexedDbRef?: IDBFactory | null;
  storageManager?: StorageManager | null;
}): Promise<FullResetResult>;
