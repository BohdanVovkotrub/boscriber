const PARAGRAPH_PAUSE_SECONDS = 2.5;
const PARAGRAPH_MAX_SENTENCES = 3;
const PARAGRAPH_MAX_CHARS = 280;

function pad2(value) {
  return String(Math.floor(Math.max(0, value))).padStart(2, '0');
}

function pad3(value) {
  return String(Math.floor(Math.max(0, value))).padStart(3, '0');
}

function splitTimeParts(seconds) {
  const safeMs = Math.max(0, Math.round((Number.isFinite(seconds) ? seconds : 0) * 1000));
  const ms = safeMs % 1000;
  const totalSec = Math.floor(safeMs / 1000);
  const s = totalSec % 60;
  const totalMin = Math.floor(totalSec / 60);
  const m = totalMin % 60;
  const h = Math.floor(totalMin / 60);
  return { h, m, s, ms };
}

/** Formats seconds as strict SubRip timestamp `HH:MM:SS,mmm`. */
export function formatSrtTimestamp(seconds) {
  const { h, m, s, ms } = splitTimeParts(seconds);
  return `${pad2(h)}:${pad2(m)}:${pad2(s)},${pad3(ms)}`;
}

/** Formats seconds as WebVTT timestamp `HH:MM:SS.mmm`. */
export function formatVttTimestamp(seconds) {
  const { h, m, s, ms } = splitTimeParts(seconds);
  return `${pad2(h)}:${pad2(m)}:${pad2(s)}.${pad3(ms)}`;
}

/** Formats seconds as compact `MM:SS` (or `H:MM:SS` for recordings >= 1 hour). */
export function formatShortTimestamp(seconds) {
  const { h, m, s } = splitTimeParts(seconds);
  return h > 0 ? `${h}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
}

/**
 * Normalizes raw transcript segments into clean, monotonic, non-empty cue items.
 * Falls back to a single segment if only plain text is available.
 */
export function normalizeTranscriptSegments(segments = [], fallbackText = '') {
  const cleaned = [];
  if (Array.isArray(segments)) {
    for (const seg of segments) {
      const text = String(seg?.text ?? '').replace(/\s+/g, ' ').trim();
      if (!text) continue;
      const rawStart = Number.isFinite(seg?.start) ? Math.max(0, Number(seg.start)) : 0;
      const prevEnd = cleaned.length > 0 ? cleaned[cleaned.length - 1].end : 0;
      const start = Math.max(rawStart, prevEnd);
      const rawEnd = Number.isFinite(seg?.end) ? Number(seg.end) : start + 2;
      const end = rawEnd > start ? rawEnd : start + 0.5;
      cleaned.push({
        start,
        end,
        text,
        language: typeof seg?.language === 'string' && seg.language.trim() ? seg.language.trim() : undefined,
      });
    }
  }

  if (cleaned.length > 0) return cleaned;

  const trimmedFallback = String(fallbackText ?? '').replace(/\s+/g, ' ').trim();
  if (!trimmedFallback) return [];
  return [{ start: 0, end: 3, text: trimmedFallback, language: undefined }];
}

function countSentences(text) {
  const matches = text.match(/[.!?…]+(?=\s|$)/g);
  return matches ? matches.length : 0;
}

/**
 * Groups speech segments into natural, human-readable paragraphs using pause gaps,
 * language switches, and sentence/length boundaries (avoiding walls of text).
 */
export function buildReadableParagraphs(segments = [], fallbackText = '') {
  const normalized = normalizeTranscriptSegments(segments, fallbackText);
  if (normalized.length === 0) return [];

  // If we only had a single fallback text block with no real segments, split long text by sentences.
  if ((!Array.isArray(segments) || segments.length === 0) && normalized.length === 1) {
    const raw = String(fallbackText ?? '').trim();
    const existingLines = raw.split(/\n{2,}/).map((p) => p.replace(/\s+/g, ' ').trim()).filter(Boolean);
    if (existingLines.length > 1) return existingLines;

    const sentences = raw.replace(/\s+/g, ' ').split(/(?<=[.!?…])\s+/).filter(Boolean);
    if (sentences.length <= PARAGRAPH_MAX_SENTENCES) {
      return [raw.replace(/\s+/g, ' ')];
    }
    const grouped = [];
    for (let i = 0; i < sentences.length; i += PARAGRAPH_MAX_SENTENCES) {
      grouped.push(sentences.slice(i, i + PARAGRAPH_MAX_SENTENCES).join(' '));
    }
    return grouped;
  }

  const paragraphs = [];
  let currentParts = [];
  let currentChars = 0;
  let currentSentences = 0;
  let prevSegment = null;

  const flush = () => {
    if (currentParts.length === 0) return;
    paragraphs.push(currentParts.join(' '));
    currentParts = [];
    currentChars = 0;
    currentSentences = 0;
  };

  for (const seg of normalized) {
    if (prevSegment) {
      const gap = seg.start - prevSegment.end;
      const langChanged = Boolean(prevSegment.language && seg.language && prevSegment.language !== seg.language);
      const prevEndedSentence = /[.!?…]["»”)]*$/.test(prevSegment.text);
      const reachedSoftLimit =
        prevEndedSentence &&
        (currentSentences >= PARAGRAPH_MAX_SENTENCES || currentChars >= PARAGRAPH_MAX_CHARS);

      if (gap >= PARAGRAPH_PAUSE_SECONDS || langChanged || reachedSoftLimit) {
        flush();
      }
    }

    currentParts.push(seg.text);
    currentChars += seg.text.length + 1;
    currentSentences += Math.max(countSentences(seg.text), /[.!?…]["»”)]*$/.test(seg.text) ? 1 : 0);
    prevSegment = seg;
  }

  flush();
  return paragraphs;
}

/** Formats transcript as clean readable paragraphs separated by blank lines. */
export function formatTranscriptReadable(segments = [], fallbackText = '') {
  return buildReadableParagraphs(segments, fallbackText).join('\n\n');
}

/** Formats transcript with compact `[MM:SS]` timestamps per segment. */
export function formatTranscriptTimestamped(segments = [], fallbackText = '') {
  const normalized = normalizeTranscriptSegments(segments, fallbackText);
  if (normalized.length === 0) return '';
  const distinctLanguages = new Set(normalized.map((s) => s.language).filter(Boolean));
  const includeLanguage = distinctLanguages.size > 1;

  return normalized
    .map((seg) => {
      const langTag = includeLanguage && seg.language ? ` [${seg.language}]` : '';
      return `[${formatShortTimestamp(seg.start)}]${langTag} ${seg.text}`;
    })
    .join('\n');
}

/** Formats transcript as standard SubRip (`.srt`) subtitle file. */
export function formatTranscriptSrt(segments = [], fallbackText = '') {
  const normalized = normalizeTranscriptSegments(segments, fallbackText);
  if (normalized.length === 0) return '';

  return normalized
    .map(
      (seg, index) =>
        `${index + 1}\n${formatSrtTimestamp(seg.start)} --> ${formatSrtTimestamp(seg.end)}\n${seg.text}`,
    )
    .join('\n\n');
}

/** Formats transcript as standard WebVTT (`.vtt`) subtitle file. */
export function formatTranscriptVtt(segments = [], fallbackText = '') {
  const normalized = normalizeTranscriptSegments(segments, fallbackText);
  if (normalized.length === 0) return '';

  const cues = normalized
    .map((seg) => `${formatVttTimestamp(seg.start)} --> ${formatVttTimestamp(seg.end)}\n${seg.text}`)
    .join('\n\n');
  return `WEBVTT\n\n${cues}`;
}

/** Formats transcript as a clean Markdown document with heading and timestamped paragraphs. */
export function formatTranscriptMarkdown(segments = [], fallbackText = '', { title = 'Транскрипт' } = {}) {
  const normalized = normalizeTranscriptSegments(segments, fallbackText);
  if (normalized.length === 0) return '';

  const body = normalized
    .map((seg) => `**[${formatShortTimestamp(seg.start)}]** ${seg.text}`)
    .join('\n\n');
  return `# ${title}\n\n${body}\n`;
}

/** Builds a clean export filename and MIME type for a given format. */
export function buildExportFileMeta(sourceName = '', format = 'txt', now = new Date()) {
  const rawBase = String(sourceName ?? '')
    .replace(/\.[^/.]+$/, '')
    .replace(/[<>:"/\\|?*\x00-\x1F]+/g, '-')
    .trim();

  const fallbackBase = `whisper-${now.getFullYear()}-${pad2(now.getMonth() + 1)}-${pad2(now.getDate())}-${pad2(now.getHours())}${pad2(now.getMinutes())}`;
  const base = rawBase || fallbackBase;

  switch (format) {
    case 'srt':
      return { filename: `${base}.srt`, mimeType: 'application/x-subrip;charset=utf-8' };
    case 'vtt':
      return { filename: `${base}.vtt`, mimeType: 'text/vtt;charset=utf-8' };
    case 'timestamps':
      return { filename: `${base}-timestamps.txt`, mimeType: 'text/plain;charset=utf-8' };
    case 'md':
      return { filename: `${base}.md`, mimeType: 'text/markdown;charset=utf-8' };
    case 'txt':
    default:
      return { filename: `${base}.txt`, mimeType: 'text/plain;charset=utf-8' };
  }
}

/** Formats transcript content for the requested export format. */
export function buildTranscriptExport(format, segments = [], fallbackText = '', options = {}) {
  switch (format) {
    case 'srt':
      return formatTranscriptSrt(segments, fallbackText);
    case 'vtt':
      return formatTranscriptVtt(segments, fallbackText);
    case 'timestamps':
      return formatTranscriptTimestamped(segments, fallbackText);
    case 'md':
      return formatTranscriptMarkdown(segments, fallbackText, {
        title: options.sourceName ? options.sourceName.replace(/\.[^/.]+$/, '') : 'Транскрипт',
      });
    case 'txt':
    default:
      return formatTranscriptReadable(segments, fallbackText);
  }
}

/** Triggers a client-side file download cleanly in desktop and mobile browsers. */
export function triggerTextDownload(content, filename, mimeType = 'text/plain;charset=utf-8') {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || !content) return false;
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  try {
    link.click();
    return true;
  } finally {
    document.body.removeChild(link);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
