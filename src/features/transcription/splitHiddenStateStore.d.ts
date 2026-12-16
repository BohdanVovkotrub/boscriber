export const SPLIT_HIDDEN_STATE_DIR: string;
export const SPLIT_MIN_FREE_STORAGE_BYTES: number;

export interface SplitHiddenStateMeta {
  sessionId: string;
  modelId: string;
  segmentId: string;
  dtype: 'float16';
  dims: [number, number, number];
  byteLength: number;
}

export interface SplitHiddenStateStore {
  backend: 'opfs' | 'single-segment-memory';
  sessionId: string;
  maxSafeBatchSegments: number;
  writeSegment: (
    segmentId: string,
    data: Uint16Array,
    options: { dims: [number, number, number]; dtype?: 'float16' },
  ) => Promise<SplitHiddenStateMeta>;
  readSegment: (segmentId: string) => Promise<{ data: Uint16Array; meta: SplitHiddenStateMeta }>;
  deleteSegment: (segmentId: string) => Promise<void>;
  cleanupSession: () => Promise<void>;
}

export function probeSplitHiddenStateStorage(options?: {
  storageManager?: StorageManager | null;
  minFreeBytes?: number;
}): Promise<{
  opfsAvailable: boolean;
  freeBytes: number | null;
  hasEnoughSpace: boolean;
  maxRecommendedBatchSegments: number;
}>;

export function cleanupAllSplitTempSessions(options?: {
  storageManager?: StorageManager | null;
  keepSessionId?: string | null;
}): Promise<{
  supported: boolean;
  removedSessions: number;
}>;

export function createSplitHiddenStateStore(options: {
  sessionId: string;
  modelId: string;
  storageManager?: StorageManager | null;
  allowSingleSegmentMemoryFallback?: boolean;
}): Promise<SplitHiddenStateStore>;
