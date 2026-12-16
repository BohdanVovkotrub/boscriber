import assert from 'node:assert/strict';
import test from 'node:test';
import {
  computeZeroCrossingRate,
  createAdaptiveEnergyVad,
} from '../src/features/transcription/energyVad.js';

function makeSineFrame(length, sampleRate, frequencyHz, amplitude) {
  const frame = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    frame[i] = amplitude * Math.sin((2 * Math.PI * frequencyHz * i) / sampleRate);
  }
  return frame;
}

test('computes Zero Crossing Rate accurately to separate low-frequency thumps from speech-band energy', () => {
  const dcThump = new Float32Array(1536).fill(0.2);
  const speechBand = makeSineFrame(1536, 16_000, 1200, 0.15);

  assert.equal(computeZeroCrossingRate(dcThump), 0);
  const speechZcr = computeZeroCrossingRate(speechBand);
  assert.ok(speechZcr > 0.1 && speechZcr < 0.25, `expected mid-band ZCR, got ${speechZcr}`);
});

test('detects speech start, preserves pre-speech padding, and emits speech-end after silence redemption', () => {
  const vad = createAdaptiveEnergyVad({
    sampleRate: 16_000,
    frameSamples: 1600, // 100ms per frame
    minRmsThreshold: 0.02,
    noiseMultiplier: 2,
    speechAttackFrames: 2,
    preSpeechPadMs: 200,
    minSpeechMs: 300,
    redemptionMs: 300,
  });

  const quiet = makeSineFrame(1600, 16_000, 300, 0.002);
  const thump = new Float32Array(1600).fill(0.25); // High RMS, ZCR = 0 (rejected!)
  const speech = makeSineFrame(1600, 16_000, 1000, 0.12);

  // Quiet background adapts noise floor, thump is ignored.
  assert.equal(vad.processFrame(quiet).event, null);
  assert.equal(vad.processFrame(thump).event, null);
  assert.equal(vad.processFrame(quiet).event, null);

  // Two consecutive speech frames trigger speech-start.
  assert.equal(vad.processFrame(speech).event, null);
  assert.deepEqual(vad.processFrame(speech).event, { type: 'speech-start' });
  assert.equal(vad.processFrame(speech).event, null);
  assert.equal(vad.processFrame(speech).event, null);

  // Three silence frames (300ms) trigger speech-end with pre-speech padding preserved.
  assert.equal(vad.processFrame(quiet).event, null);
  assert.equal(vad.processFrame(quiet).event, null);
  const endResult = vad.processFrame(quiet);
  assert.equal(endResult.event?.type, 'speech-end');
  assert.ok(endResult.event.audio.length >= 4800);
});

test('emits misfire for short noise bursts and flushes active speech cleanly on stop', () => {
  const vad = createAdaptiveEnergyVad({
    sampleRate: 16_000,
    frameSamples: 1600,
    speechAttackFrames: 1,
    preSpeechPadMs: 0,
    minSpeechMs: 300,
    redemptionMs: 200,
  });

  const quiet = new Float32Array(1600);
  const speech = makeSineFrame(1600, 16_000, 1000, 0.12);

  // 100ms speech (< 300ms) followed by 200ms silence -> misfire.
  assert.deepEqual(vad.processFrame(speech).event, { type: 'speech-start' });
  assert.equal(vad.processFrame(quiet).event, null);
  assert.deepEqual(vad.processFrame(quiet).event, { type: 'misfire' });

  // 400ms active speech flushed directly on Stop -> speech-end.
  assert.deepEqual(vad.processFrame(speech).event, { type: 'speech-start' });
  vad.processFrame(speech);
  vad.processFrame(speech);
  vad.processFrame(speech);
  const flushed = vad.flush();
  assert.equal(flushed?.type, 'speech-end');
  assert.equal(flushed.audio.length, 6400);
  assert.equal(vad.flush(), null);
  assert.throws(() => createAdaptiveEnergyVad({ minRmsThreshold: 0 }), RangeError);
});
