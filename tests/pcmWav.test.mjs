import assert from 'node:assert/strict';
import test from 'node:test';
import { encodeMonoWavBytes, mixChannelsToMono } from '../src/features/transcription/pcmWav.js';

test('mixes multi-channel PCM buffers to mono accurately', () => {
  assert.equal(mixChannelsToMono([]).length, 0);

  const single = mixChannelsToMono([new Float32Array([0.25, -0.5])]);
  assert.deepEqual(Array.from(single), [0.25, -0.5]);

  const stereo = mixChannelsToMono([
    new Float32Array([1.0, -0.5, 0.2]),
    new Float32Array([0.0, 0.5, 0.6]),
  ]);
  assert.equal(stereo.length, 3);
  assert.ok(Math.abs(stereo[0] - 0.5) < 1e-6);
  assert.ok(Math.abs(stereo[1] - 0.0) < 1e-6);
  assert.ok(Math.abs(stereo[2] - 0.4) < 1e-6);
});

test('encodes valid 16-bit mono RIFF/WAVE header and clamps out-of-range PCM samples', () => {
  const samples = new Float32Array([0, 1.5, -1.5, 0.5]);
  const bytes = encodeMonoWavBytes(samples, 16_000);
  const view = new DataView(bytes.buffer);

  assert.equal(bytes.byteLength, 44 + samples.length * 2);
  assert.equal(String.fromCharCode(...bytes.slice(0, 4)), 'RIFF');
  assert.equal(String.fromCharCode(...bytes.slice(8, 12)), 'WAVE');
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // mono
  assert.equal(view.getUint32(24, true), 16_000);
  assert.equal(view.getUint16(34, true), 16); // 16-bit
  assert.equal(view.getUint32(40, true), samples.length * 2);

  assert.equal(view.getInt16(44, true), 0);
  assert.equal(view.getInt16(46, true), 32767);
  assert.equal(view.getInt16(48, true), -32768);
});
