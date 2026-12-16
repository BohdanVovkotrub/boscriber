import assert from 'node:assert/strict';
import test from 'node:test';
import {
  disposePipelineSafely,
  isEmptyDecoderOutputError,
  resolveLiveSegmentLanguage,
} from '../src/features/transcription/liveInference.js';

test('recognizes empty decoder output errors without matching unrelated errors', () => {
  assert.equal(isEmptyDecoderOutputError(new Error('token_ids must be a non-empty array of integers.')), true);
  assert.equal(isEmptyDecoderOutputError('TOKEN_IDS MUST BE A NON-EMPTY ARRAY OF INTEGERS'), true);
  assert.equal(isEmptyDecoderOutputError(new Error('WebGPU device lost')), false);
});

test('safely disposes loaded pipelines, model fallbacks, and rejected promises', async () => {
  let disposedDirect = false;
  assert.equal(
    await disposePipelineSafely(Promise.resolve({ dispose: async () => { disposedDirect = true; } })),
    true,
  );
  assert.equal(disposedDirect, true);

  let disposedModel = false;
  assert.equal(
    await disposePipelineSafely(Promise.resolve({ model: { dispose: async () => { disposedModel = true; } } })),
    true,
  );
  assert.equal(disposedModel, true);

  assert.equal(await disposePipelineSafely(Promise.reject(new Error('load failed'))), false);
  assert.equal(await disposePipelineSafely(null), false);
});

test('resolves explicit language in Live mode, reuses cached interim language, and probes on finalization', async () => {
  let probeCount = 0;
  const probeLanguage = async () => {
    probeCount += 1;
    return 'uk';
  };

  // Explicit manual language skips probing.
  assert.deepEqual(
    await resolveLiveSegmentLanguage({
      requestedLanguage: 'ukrainian',
      utteranceId: 1,
      isInterim: false,
      cachedUtterance: null,
      probeLanguage,
    }),
    { language: 'ukrainian', probed: false, fromCache: false },
  );
  assert.equal(probeCount, 0);

  // Repeated interim for the same utterance reuses cached probed language.
  assert.deepEqual(
    await resolveLiveSegmentLanguage({
      requestedLanguage: null,
      utteranceId: 2,
      isInterim: true,
      cachedUtterance: { utteranceId: 2, language: 'uk' },
      probeLanguage,
    }),
    { language: 'uk', probed: false, fromCache: true },
  );
  assert.equal(probeCount, 0);

  // Finalization always probes the complete utterance cleanly.
  assert.deepEqual(
    await resolveLiveSegmentLanguage({
      requestedLanguage: null,
      utteranceId: 2,
      isInterim: false,
      cachedUtterance: { utteranceId: 2, language: 'uk' },
      probeLanguage,
    }),
    { language: 'uk', probed: true, fromCache: false },
  );
  assert.equal(probeCount, 1);

  // Undetermined probe returns null so full transcription is safely skipped.
  assert.deepEqual(
    await resolveLiveSegmentLanguage({
      requestedLanguage: null,
      utteranceId: 3,
      isInterim: false,
      cachedUtterance: null,
      probeLanguage: async () => null,
    }),
    { language: null, probed: true, fromCache: false },
  );
});
