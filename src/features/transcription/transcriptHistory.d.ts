export const TRANSCRIPT_HISTORY_STORAGE_KEY: string;
export const MAX_TRANSCRIPT_HISTORY_ITEMS: number;

export interface TranscriptHistorySegment {
  start: number;
  end: number;
  text: string;
  language?: string;
}

export interface TranscriptHistoryItem {
  id: string;
  createdAt: number;
  sourceName: string;
  modelId: string;
  text: string;
  segments: TranscriptHistorySegment[];
}

export function loadTranscriptHistory(storage?: Pick<Storage, 'getItem'> | null): TranscriptHistoryItem[];
export function saveTranscriptHistory(
  items: TranscriptHistoryItem[],
  storage?: Pick<Storage, 'setItem' | 'removeItem'> | null,
): TranscriptHistoryItem[];
export function addTranscriptHistoryItem(
  entry: {
    sourceName?: string;
    modelId?: string;
    text: string;
    segments?: TranscriptHistorySegment[];
    createdAt?: number;
    id?: string;
  },
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null,
): TranscriptHistoryItem[];
export function updateTranscriptHistoryItem(
  id: string,
  updates: { sourceName?: string; text?: string; segments?: TranscriptHistorySegment[] },
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null,
): TranscriptHistoryItem[];
export function upsertTranscriptHistoryItem(
  entry: {
    id?: string | null;
    sourceName?: string;
    modelId?: string;
    text: string;
    segments?: TranscriptHistorySegment[];
    createdAt?: number;
  },
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null,
): { id: string | null; items: TranscriptHistoryItem[] };
export function deleteTranscriptHistoryItem(
  id: string,
  storage?: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null,
): TranscriptHistoryItem[];
export function clearTranscriptHistory(storage?: Pick<Storage, 'removeItem'> | null): TranscriptHistoryItem[];
export function formatHistoryTimestamp(timestamp: number, now?: Date): string;
