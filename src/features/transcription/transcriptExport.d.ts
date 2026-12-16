export type TranscriptExportFormat = 'txt' | 'timestamps' | 'srt' | 'vtt' | 'md';

export interface TranscriptCue {
  start: number;
  end: number;
  text: string;
  language?: string;
}

export function formatSrtTimestamp(seconds: number): string;
export function formatVttTimestamp(seconds: number): string;
export function formatShortTimestamp(seconds: number): string;
export function normalizeTranscriptSegments(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): TranscriptCue[];
export function buildReadableParagraphs(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): string[];
export function formatTranscriptReadable(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): string;
export function formatTranscriptTimestamped(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): string;
export function formatTranscriptSrt(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): string;
export function formatTranscriptVtt(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
): string;
export function formatTranscriptMarkdown(
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
  options?: { title?: string },
): string;
export function buildExportFileMeta(
  sourceName?: string,
  format?: TranscriptExportFormat,
  now?: Date,
): { filename: string; mimeType: string };
export function buildTranscriptExport(
  format: TranscriptExportFormat,
  segments?: Array<{ start?: number; end?: number; text?: string; language?: string }>,
  fallbackText?: string,
  options?: { sourceName?: string },
): string;
export function triggerTextDownload(content: string, filename: string, mimeType?: string): boolean;
