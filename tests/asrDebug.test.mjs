import assert from 'node:assert/strict';
import test from 'node:test';
import { createAsrDebugLogger } from '../src/features/transcription/asrDebug.js';

test('does not emit debug records when diagnostics are disabled', () => {
  const records = [];
  createAsrDebugLogger(false, (record) => records.push(record))('run-start', { modelId: 'model' });
  assert.deepEqual(records, []);
});

test('emits structured scalar diagnostics without audio, transcript, or token payloads', () => {
  const records = [];
  createAsrDebugLogger(true, (record) => records.push(record))('segment-complete', {
    segment: 1,
    language: 'uk',
    audioDurationSeconds: 7.68,
    audio: new Float32Array([1, 2]),
    transcript: 'private recognized words',
    generated: { tokenIds: [1, 2], text: 'private output' },
  });

  assert.equal(records.length, 1);
  assert.equal(records[0].event, 'segment-complete');
  assert.match(records[0].timestamp, /^\d{4}-\d{2}-\d{2}T/);
  assert.equal(records[0].segment, 1);
  assert.equal(records[0].language, 'uk');
  assert.equal(records[0].audioDurationSeconds, 7.68);
  assert.equal('audio' in records[0], false);
  assert.equal('transcript' in records[0], false);
  assert.deepEqual(records[0].generated, {});
});

test('redacts typed arrays, ArrayBuffers, and nested private fields under arbitrary keys', () => {
  const records = [];
  createAsrDebugLogger(true, (record) => records.push(record))('vad-complete', {
    rawChunk: new Float32Array([0.1, -0.2]),
    rawBuffer: new ArrayBuffer(8),
    segments: [
      {
        number: 1,
        durationSeconds: 7.68,
        pcm: new Int16Array([1, 2, 3]),
        transcript: 'hidden',
      },
      new Uint8Array([4, 5]),
    ],
  });

  assert.equal(records.length, 1);
  assert.equal('rawChunk' in records[0], false);
  assert.equal('rawBuffer' in records[0], false);
  assert.deepEqual(records[0].segments, [
    { number: 1, durationSeconds: 7.68 },
  ]);
});
