import assert from 'node:assert/strict';
import test from 'node:test';
import {
  extractFirstGeneratedTokenId,
  extractWhisperLanguageCandidates,
  getWhisperLanguageCode,
  parseWhisperLanguageToken,
} from '../src/features/transcription/whisperLanguage.js';

test('extracts Whisper language codes from the first generated token', () => {
  const output = {
    0: { tolist: () => [50258, 50271, 50359] },
  };

  assert.equal(getWhisperLanguageCode(output, ([id]) => id === 50271 ? '<|uk|>' : ''), 'uk');
});

test('supports tensor-like output and three-letter language tokens', () => {
  const output = { tolist: () => [[50258n, 50304n]] };
  assert.equal(extractFirstGeneratedTokenId(output), 50304);
  assert.equal(parseWhisperLanguageToken('<|yue|>'), 'yue');
});

test('returns null for malformed generated sequences or non-language tokens', () => {
  assert.equal(extractFirstGeneratedTokenId({ 0: { tolist: () => [50258] } }), null);
  assert.equal(parseWhisperLanguageToken('<|transcribe|>'), null);
  assert.equal(getWhisperLanguageCode([[50258, 1]], () => '<|not-a-language|>'), null);
});

test('computes sorted softmax probabilities strictly across valid language tokens', () => {
  const logits = new Float32Array([0, 102, 100, 95, 101]);
  const langToId = {
    '<|en|>': 3,
    '<|ru|>': 1,
    '<|uk|>': 4,
    '<|pl|>': 2,
    '<|transcribe|>': 0,
    '<|de|>': 99,
  };

  const candidates = extractWhisperLanguageCandidates(logits, langToId, 3);
  assert.equal(candidates.length, 3);
  assert.deepEqual(candidates.map((c) => c.language), ['ru', 'uk', 'pl']);
  assert.ok(candidates[0].probability > candidates[1].probability);
  assert.ok(candidates[1].probability > candidates[2].probability);
  assert.ok(candidates[0].probability + candidates[1].probability + candidates[2].probability <= 1.0001);
  assert.throws(() => extractWhisperLanguageCandidates(logits, langToId, 0), RangeError);
});
