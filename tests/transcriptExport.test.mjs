import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildExportFileMeta,
  buildReadableParagraphs,
  buildTranscriptExport,
  formatShortTimestamp,
  formatSrtTimestamp,
  formatTranscriptMarkdown,
  formatTranscriptReadable,
  formatTranscriptSrt,
  formatTranscriptTimestamped,
  formatTranscriptVtt,
  formatVttTimestamp,
} from '../src/features/transcription/transcriptExport.js';

test('formats SRT, WebVTT, and short timestamps accurately including hour rollovers and rounding', () => {
  assert.equal(formatSrtTimestamp(0), '00:00:00,000');
  assert.equal(formatSrtTimestamp(5.234), '00:00:05,234');
  assert.equal(formatSrtTimestamp(3661.9999), '01:01:02,000');
  assert.equal(formatVttTimestamp(65.5), '00:01:05.500');
  assert.equal(formatShortTimestamp(75), '01:15');
  assert.equal(formatShortTimestamp(3665), '1:01:05');
});

test('groups segments into readable paragraphs by pause gap and language switches without walls of text', () => {
  const segments = [
    { start: 0, end: 2.1, text: 'Привіт, це перше речення.', language: 'uk' },
    { start: 2.4, end: 4.5, text: 'А це продовження думки.', language: 'uk' },
    { start: 8.0, end: 10.2, text: 'Після довгої паузи починається новий абзац.', language: 'uk' },
    { start: 10.5, end: 12.8, text: 'And now we switched to English.', language: 'en' },
  ];

  const paragraphs = buildReadableParagraphs(segments);
  assert.deepEqual(paragraphs, [
    'Привіт, це перше речення. А це продовження думки.',
    'Після довгої паузи починається новий абзац.',
    'And now we switched to English.',
  ]);
  assert.equal(formatTranscriptReadable(segments), paragraphs.join('\n\n'));
});

test('formats standard SRT, WebVTT, timestamped text, and Markdown cleanly', () => {
  const segments = [
    { start: 0.5, end: 3.25, text: 'Перша фраза.', language: 'uk' },
    { start: 3.5, end: 6.0, text: 'Друга фраза.', language: 'uk' },
  ];

  assert.equal(
    formatTranscriptSrt(segments),
    '1\n00:00:00,500 --> 00:00:03,250\nПерша фраза.\n\n2\n00:00:03,500 --> 00:00:06,000\nДруга фраза.',
  );

  assert.equal(
    formatTranscriptVtt(segments),
    'WEBVTT\n\n00:00:00.500 --> 00:00:03.250\nПерша фраза.\n\n00:00:03.500 --> 00:00:06.000\nДруга фраза.',
  );

  assert.equal(
    formatTranscriptTimestamped(segments),
    '[00:00] Перша фраза.\n[00:03] Друга фраза.',
  );

  assert.match(formatTranscriptMarkdown(segments, '', { title: 'Інтерв’ю' }), /^# Інтерв’ю\n\n\*\*\[00:00\]\*\* Перша фраза\./);
});

test('falls back cleanly to plain text when segments are absent and builds safe export filenames', () => {
  const srt = buildTranscriptExport('srt', [], 'Лише суцільний текст.');
  assert.equal(srt, '1\n00:00:00,000 --> 00:00:03,000\nЛише суцільний текст.');

  assert.deepEqual(buildExportFileMeta('meeting 01.m4a', 'srt'), {
    filename: 'meeting 01.srt',
    mimeType: 'application/x-subrip;charset=utf-8',
  });
  assert.deepEqual(buildExportFileMeta('meeting 01.m4a', 'timestamps'), {
    filename: 'meeting 01-timestamps.txt',
    mimeType: 'text/plain;charset=utf-8',
  });

  const fixedDate = new Date(2026, 11, 11, 17, 40);
  assert.equal(buildExportFileMeta('', 'vtt', fixedDate).filename, 'whisper-2026-12-11-1740.vtt');
  assert.equal(buildExportFileMeta('', 'md', fixedDate).filename, 'whisper-2026-12-11-1740.md');
});
