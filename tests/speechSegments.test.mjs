import assert from 'node:assert/strict';
import test from 'node:test';
import { mergeSpeechRegions, normalizeVadSpeechRegions, splitLongSpeechRegions } from '../src/features/transcription/speechSegments.js';

test('normalizes VAD millisecond timestamps while retaining the buffered audio duration', () => {
  const [segment] = normalizeVadSpeechRegions([{
    start: 21_200,
    end: 51_390,
    audio: new Float32Array(31.39 * 16_000),
  }]);

  assert.equal(segment.start, 20_000);
  assert.equal(segment.end, 51_390);
  const regions = splitLongSpeechRegions([segment], [], { frameSeconds: 0.096 });
  assert.equal(regions.length, 2);
  assert.equal(regions[0].start, 20);
  assert.ok(regions.every((region) => region.end - region.start > 15));
  assert.ok(regions.every((region) => region.end - region.start < 16));
});

test('cuts an overlong VAD region at the lowest score within the 15–30 second window', () => {
  const scores = Array(40).fill(0.8);
  scores[16] = 0.02;
  scores[15] = 0.1;

  const regions = splitLongSpeechRegions([{ start: 0, end: 31_390 }], scores, {
    maxSeconds: 30,
    minCutSeconds: 15,
    frameSeconds: 1,
  });

  assert.deepEqual(regions.map(({ start, end, boundary }) => ({ start, end, boundary })), [
    { start: 0, end: 16, boundary: 'min-vad-score' },
    { start: 16, end: 31.39, boundary: 'vad' },
  ]);
  assert.ok(regions.every((region) => region.end - region.start <= 30));
});

test('repeats min-cut until every very long region fits the Whisper window', () => {
  const scores = Array(90).fill(0.8);
  scores[20] = 0.01;
  scores[40] = 0.02;
  const regions = splitLongSpeechRegions([{ start: 0, end: 65_000 }], scores, {
    maxSeconds: 30,
    minCutSeconds: 15,
    frameSeconds: 1,
  });

  assert.deepEqual(regions.map(({ start, end }) => [start, end]), [[0, 20], [20, 40], [40, 65]]);
  assert.ok(regions.every((region) => region.end - region.start <= 30));
});

test('falls back to a balanced cut if VAD scores are unavailable', () => {
  const regions = splitLongSpeechRegions([{ start: 2_000, end: 33_390 }], [], {
    maxSeconds: 30,
    minCutSeconds: 15,
    frameSeconds: 1,
  });

  assert.equal(regions[0].boundary, 'fallback');
  assert.equal(regions[0].end, 17.695);
  assert.equal(regions[1].start, 17.695);
});

test('merges VAD regions by their complete time span and preserves original pauses', () => {
  const samples = new Float32Array(30).map((_, index) => index);
  const merged = mergeSpeechRegions([
    { start: 0, end: 8, sourceSegmentIndex: 0, boundary: 'vad' },
    { start: 9, end: 18, sourceSegmentIndex: 1, boundary: 'vad' },
    { start: 20, end: 30, sourceSegmentIndex: 2, boundary: 'vad' },
  ], samples, 1, 30);

  assert.equal(merged.length, 1);
  assert.deepEqual(Array.from(merged[0].audio), Array.from(samples));
  assert.deepEqual(merged[0].sourceSegmentIndexes, [0, 1, 2]);
});

test('does not merge a pair whose full time span exceeds the model window', () => {
  const samples = new Float32Array(40);
  const merged = mergeSpeechRegions([
    { start: 0, end: 20, sourceSegmentIndex: 0 },
    { start: 21, end: 40, sourceSegmentIndex: 1 },
  ], samples, 1, 30);

  assert.equal(merged.length, 2);
});

test('Auto mode merges only neighbouring regions with the same detected language', () => {
  const samples = new Float32Array(30);
  const regions = [
    { start: 0, end: 6, sourceSegmentIndex: 0, language: 'uk' },
    { start: 7, end: 12, sourceSegmentIndex: 1, language: 'uk' },
    { start: 13, end: 18, sourceSegmentIndex: 2, language: 'ru' },
    { start: 19, end: 20, sourceSegmentIndex: 3 },
  ];

  const merged = mergeSpeechRegions(regions, samples, 1, 30, { languageAware: true });

  assert.deepEqual(merged.map((region) => [region.start, region.end, region.language]), [
    [0, 12, 'uk'],
    [13, 18, 'ru'],
    [19, 20, undefined],
  ]);
});

test('ignores empty and invalid VAD intervals and rejects invalid configuration', () => {
  assert.deepEqual(splitLongSpeechRegions([{ start: 1, end: 1 }], []), []);
  assert.throws(() => splitLongSpeechRegions([], [], { minCutSeconds: 0 }), RangeError);
  assert.throws(() => mergeSpeechRegions([], new Float32Array(), 0), RangeError);
});
