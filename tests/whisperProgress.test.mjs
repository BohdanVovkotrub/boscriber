import assert from 'node:assert/strict';
import test from 'node:test';

import {
  createWhisperProgressReporter,
  estimateWhisperChunkCount,
} from '../src/features/transcription/whisperProgress.js';

test('counts pipeline chunks with Whisper overlap for short and long audio', () => {
  assert.equal(estimateWhisperChunkCount(30 * 16_000, 16_000, 30, 5), 1);
  assert.equal(estimateWhisperChunkCount(56 * 16_000, 16_000, 30, 5), 3);
});

test('advances progress from generated tokens and completed chunks', () => {
  const progressValues = [];
  const reporter = createWhisperProgressReporter(2, (progress) => progressValues.push(progress), 4);
  const streamer = reporter.createStreamer();

  streamer.put([[50258n]]); // Prompt is excluded.
  streamer.put([[50259n]]);
  streamer.put([[50358n]]);
  reporter.completeChunk();
  const secondStreamer = reporter.createStreamer();
  secondStreamer.put([[50258n]]);
  secondStreamer.put([[50358n]]);
  reporter.completeChunk();

  assert.ok(progressValues.length > 2);
  assert.deepEqual(progressValues, [...progressValues].sort((a, b) => a - b));
  assert.equal(progressValues.at(-1), 99);
});

test('rejects impossible Whisper chunk settings', () => {
  assert.throws(() => estimateWhisperChunkCount(16_000, 16_000, 10, 5), /Некоректні параметри/);
});
