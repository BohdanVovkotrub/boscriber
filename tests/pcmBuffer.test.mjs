import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeAudioRms,
  createPcmBuffer,
  resampleLinear,
  resampleSinc,
} from '../src/features/transcription/pcmBuffer.js';

test('accumulates PCM chunks, computes duration, flattens audio, and clears cleanly', () => {
  const buffer = createPcmBuffer(16_000);
  const first = new Float32Array([0.25, -0.25, 0.5]);
  const second = new Float32Array([0.75, -0.75]);

  buffer.append(first);
  first[0] = 0; // Ensure buffer owns its copy.
  buffer.append(new Float32Array(0));
  buffer.append(second);

  assert.equal(buffer.getSampleCount(), 5);
  assert.equal(buffer.getDurationSeconds(), 5 / 16_000);
  assert.deepEqual(Array.from(buffer.toFloat32Array()), [0.25, -0.25, 0.5, 0.75, -0.75]);

  buffer.clear();
  assert.equal(buffer.getSampleCount(), 0);
  assert.equal(buffer.toFloat32Array().length, 0);
});

test('computes scalar RMS for silence, non-zero frames, and empty arrays', () => {
  assert.equal(computeAudioRms(new Float32Array(0)), 0);
  assert.equal(computeAudioRms(new Float32Array([0, 0, 0])), 0);
  assert.ok(Math.abs(computeAudioRms(new Float32Array([0.5, -0.5, 0.5, -0.5])) - 0.5) < 1e-6);
});

test('resamples mono PCM linearly for ScriptProcessor fallback and validates rates', () => {
  const source = new Float32Array(480);
  source.fill(0.4);
  const downsampled = resampleLinear(source, 48_000, 16_000);

  assert.equal(downsampled.length, 160);
  assert.ok(downsampled.every((sample) => Math.abs(sample - 0.4) < 1e-5));
  assert.equal(resampleLinear(new Float32Array(0), 48_000, 16_000).length, 0);
  assert.throws(() => createPcmBuffer(0), RangeError);
  assert.throws(() => resampleLinear(source, 0, 16_000), RangeError);
});

test('resampleSinc preserves speech-band signals while strongly attenuating above-Nyquist aliasing', () => {
  const sampleCount = 4800; // 0.1s at 48 kHz
  const speechTone = new Float32Array(sampleCount);
  const aliasingTone = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i += 1) {
    speechTone[i] = Math.sin((2 * Math.PI * 1000 * i) / 48_000); // 1 kHz (speech band)
    aliasingTone[i] = Math.sin((2 * Math.PI * 12_000 * i) / 48_000); // 12 kHz (> 8 kHz Nyquist of 16 kHz)
  }

  const downSpeech = resampleSinc(speechTone, 48_000, 16_000);
  const downAliasSinc = resampleSinc(aliasingTone, 48_000, 16_000);
  const downAliasLinear = resampleLinear(aliasingTone, 48_000, 16_000);

  assert.equal(downSpeech.length, 1600);
  // Skip tiny edge transients (first/last 20 samples) when measuring steady-state RMS
  const speechRms = computeAudioRms(downSpeech.subarray(20, 1580));
  const aliasSincRms = computeAudioRms(downAliasSinc.subarray(20, 1580));
  const aliasLinearRms = computeAudioRms(downAliasLinear.subarray(20, 1580));

  assert.ok(speechRms > 0.68, `expected speech band preserved, got RMS ${speechRms}`);
  assert.ok(aliasSincRms < 0.03, `expected 12 kHz aliasing suppressed, got RMS ${aliasSincRms}`);
  assert.ok(aliasSincRms < aliasLinearRms / 15, 'sinc must suppress aliasing far better than linear');
});
