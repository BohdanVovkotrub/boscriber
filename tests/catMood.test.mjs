import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ALL_CAT_MOODS,
  CAT_SCENES,
  computePartialReliefSeconds,
  computeWaitThresholds,
  estimateRemainingSeconds,
  resolveCatScene,
  resolveCatTransition,
} from '../src/ui/catMood.js';

test('provides 20 distinct doodle cat moods covering work, wait, daily cat habits, impatience, excitement, and errors', () => {
  assert.equal(ALL_CAT_MOODS.length, 20);
  for (const requiredMood of [
    'working',
    'juggle',
    'fast',
    'waiting',
    'stretch',
    'pacing',
    'scratch',
    'coffee',
    'sausage',
    'litter',
    'smoke',
    'sad',
    'rug',
    'box',
    'tired',
    'annoyed',
    'almost',
    'excited',
    'error-shock',
    'error-panic',
  ]) {
    assert.ok(CAT_SCENES[requiredMood], `missing cat mood ${requiredMood}`);
    assert.ok(CAT_SCENES[requiredMood].caption.length > 0);
  }
});

test('scales wait thresholds non-linearly with audio duration and enforces human patience ceilings', () => {
  const shortClip = computeWaitThresholds(30);
  const fiveMin = computeWaitThresholds(300);
  const hourLong = computeWaitThresholds(3600);

  assert.equal(shortClip.calmEnd, 25);
  assert.equal(shortClip.tiredStart, 135);
  assert.equal(shortClip.annoyedStart, 240);

  assert.ok(fiveMin.tiredStart > shortClip.tiredStart);
  assert.ok(fiveMin.tiredStart < 300);

  // Even for a 60-minute file, human fatigue caps at 5 min (tired) and 8.5 min (annoyed)
  assert.equal(hourLong.tiredStart, 300);
  assert.equal(hourLong.annoyedStart, 510);
});

test('never shows tired/annoyed at start and gates "almost/excited" honestly by remaining time', () => {
  // No sessionSeed should ever look tired right at start (0–20s)
  for (let seed = 0; seed < 12; seed += 1) {
    const startScene = resolveCatScene({ phase: 'transcribing', elapsedSeconds: 5, sessionSeed: seed });
    assert.notEqual(startScene.mood, 'tired');
    assert.notEqual(startScene.mood, 'annoyed');
  }

  // Fast progress in first 5s triggers fast mood
  assert.equal(resolveCatScene({ phase: 'transcribing', percent: 35, elapsedSeconds: 2 }).mood, 'fast');

  // 78% after 60s -> ~17s left -> honestly "almost"
  assert.ok(estimateRemainingSeconds({ percent: 78, elapsedSeconds: 60 }) <= 20);
  assert.equal(resolveCatScene({ phase: 'transcribing', percent: 78, elapsedSeconds: 60 }).mood, 'almost');

  // 92% after 60s -> ~5s left -> honestly "excited"
  assert.equal(resolveCatScene({ phase: 'transcribing', percent: 92, elapsedSeconds: 60 }).mood, 'excited');

  // 78% after 400s -> ~113s left -> NOT falsely "almost"!
  const slowLong = resolveCatScene({
    phase: 'transcribing',
    percent: 78,
    elapsedSeconds: 400,
    effectiveWaitSeconds: 400,
    durationSeconds: 1800,
  });
  assert.notEqual(slowLong.mood, 'almost');
  assert.notEqual(slowLong.mood, 'excited');

  // 40-min file at 88% with explicit conservative remainingSeconds = 90s -> NOT falsely "almost" yet!
  const bufferedLong = resolveCatScene({
    phase: 'transcribing',
    percent: 88,
    elapsedSeconds: 460,
    effectiveWaitSeconds: 460,
    durationSeconds: 2400,
    remainingSeconds: 90,
  });
  assert.notEqual(bufferedLong.mood, 'almost');
  assert.notEqual(bufferedLong.mood, 'excited');

  // 40-min file at 94% with explicit conservative remainingSeconds = 40s -> honestly "almost"
  const trulyAlmost = resolveCatScene({
    phase: 'transcribing',
    percent: 94,
    elapsedSeconds: 500,
    effectiveWaitSeconds: 500,
    durationSeconds: 2400,
    remainingSeconds: 40,
  });
  assert.equal(trulyAlmost.mood, 'almost');

  // 40-min file at 97% with explicit conservative remainingSeconds = 15s -> honestly "excited"
  const trulyExcited = resolveCatScene({
    phase: 'transcribing',
    percent: 97,
    elapsedSeconds: 525,
    effectiveWaitSeconds: 525,
    durationSeconds: 2400,
    remainingSeconds: 15,
  });
  assert.equal(trulyExcited.mood, 'excited');
});

test('relieves boredom proportionally when partial text arrives and escalates to annoyed on long waits', () => {
  assert.equal(computePartialReliefSeconds(0), 0);
  const smallRelief = computePartialReliefSeconds(20);
  const bigRelief = computePartialReliefSeconds(220);
  assert.ok(bigRelief > smallRelief);
  assert.ok(bigRelief <= 75);

  // Short clip waiting 145s with no relief -> tired
  const tired = resolveCatScene({
    phase: 'transcribing',
    elapsedSeconds: 145,
    effectiveWaitSeconds: 145,
    durationSeconds: 45,
    sessionSeed: 0,
  });
  assert.equal(tired.mood, 'tired');

  // After a meaty partial arrives, effective wait drops by bigRelief -> calmer break mood
  const relieved = resolveCatScene({
    phase: 'transcribing',
    elapsedSeconds: 145,
    effectiveWaitSeconds: 145 - bigRelief,
    durationSeconds: 45,
    sessionSeed: 0,
  });
  assert.notEqual(relieved.mood, 'tired');
  assert.notEqual(relieved.mood, 'annoyed');

  // Very long wait (250s on short clip) -> annoyed
  const annoyed = resolveCatScene({
    phase: 'transcribing',
    elapsedSeconds: 250,
    effectiveWaitSeconds: 250,
    durationSeconds: 45,
    sessionSeed: 0,
  });
  assert.equal(annoyed.mood, 'annoyed');

  // Error scenes alternate cleanly
  assert.equal(resolveCatScene({ hasError: true, errorVariant: 0 }).mood, 'error-shock');
  assert.equal(resolveCatScene({ hasError: true, errorVariant: 1 }).mood, 'error-panic');
});

test('selects an appropriate smooth cartoon transition between any two moods', () => {
  assert.equal(resolveCatTransition('working', 'working'), 'none');
  assert.equal(resolveCatTransition('working', 'coffee'), 'walk-out-in');
  assert.equal(resolveCatTransition('coffee', 'waiting'), 'walk-out-in');
  assert.equal(resolveCatTransition('working', 'litter'), 'walk-out-in');
  assert.equal(resolveCatTransition('waiting', 'excited'), 'pop-bounce');
  assert.equal(resolveCatTransition('waiting', 'juggle'), 'pop-bounce');
  assert.equal(resolveCatTransition('coffee', 'error-panic'), 'jolt-shake');
  assert.equal(resolveCatTransition('tired', 'annoyed'), 'jolt-shake');
  assert.equal(resolveCatTransition('working', 'stretch'), 'morph-breath');
});
