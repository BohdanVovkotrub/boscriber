import assert from 'node:assert/strict';
import test from 'node:test';
import { runVadWithScores } from '../src/features/transcription/vadScores.js';

test('collects speech probabilities from the same Silero pass that emits speech regions', async () => {
  const originalProcess = async (_frame, handleEvent) => {
    handleEvent({ msg: 'frame-processed', probs: { isSpeech: 0.1 } });
    handleEvent({ msg: 'frame-processed', probs: { isSpeech: 0.9 } });
    handleEvent({ msg: 'speech-end', audio: new Float32Array([1, 2]) });
  };
  const vad = {
    frameProcessor: { process: originalProcess },
    async *run(samples, sampleRate) {
      assert.equal(samples.length, 2);
      assert.equal(sampleRate, 16_000);
      await this.frameProcessor.process(samples, () => {});
      yield { audio: samples, start: 0, end: 0.125 };
    },
  };

  const result = await runVadWithScores(vad, new Float32Array([1, 2]), 16_000);

  assert.deepEqual(result.speechScores, [0.1, 0.9]);
  assert.equal(result.speechSegments.length, 1);
  assert.equal(vad.frameProcessor.process, originalProcess);
});

test('restores the VAD frame processor when VAD processing fails', async () => {
  const originalProcess = async () => {};
  const vad = {
    frameProcessor: { process: originalProcess },
    async *run() {
      throw new Error('VAD error');
    },
  };

  await assert.rejects(runVadWithScores(vad, new Float32Array(), 16_000), /VAD error/);
  assert.equal(vad.frameProcessor.process, originalProcess);
});
