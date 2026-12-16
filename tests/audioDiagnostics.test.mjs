import assert from 'node:assert/strict';
import test from 'node:test';
import { summarizeAudioSegments } from '../src/features/transcription/audioDiagnostics.js';

test('reports one-based segment number, duration, and RMS for VAD arrays', () => {
  const diagnostics = summarizeAudioSegments([
    new Float32Array([1, -1, 1, -1]),
    new Float32Array([0.5, -0.5]),
  ], 2);

  assert.deepEqual(diagnostics, [
    { number: 1, durationSeconds: 2, rms: 1 },
    { number: 2, durationSeconds: 1, rms: 0.5 },
  ]);
});

test('supports inference segment objects and empty audio', () => {
  assert.deepEqual(summarizeAudioSegments([
    { audio: new Float32Array([0, 0.5, 0]) },
    { audio: new Float32Array() },
  ], 3), [
    { number: 1, durationSeconds: 1, rms: Math.sqrt(0.25 / 3) },
    { number: 2, durationSeconds: 0, rms: 0 },
  ]);
});

test('includes scalar boundary and detected-language metadata for inference regions', () => {
  assert.deepEqual(summarizeAudioSegments([{
    audio: new Float32Array([1, -1]),
    boundaries: ['min-vad-score', 'vad'],
    language: 'uk',
  }], 2), [{
    number: 1,
    durationSeconds: 1,
    rms: 1,
    boundaries: ['min-vad-score', 'vad'],
    language: 'uk',
  }]);
});

test('rejects invalid sample rates', () => {
  assert.throws(() => summarizeAudioSegments([], 0), RangeError);
});
