import assert from 'node:assert/strict';
import test from 'node:test';
import {
  detectSystemSpeechSupport,
  isAppleDevice,
  mapSystemSpeechError,
  resolveSpeechRecognitionLang,
  splitTimedTranscript,
  startSystemSpeechSession,
  SYSTEM_SPEECH_PRIVACY_NOTICE,
} from '../src/features/transcription/systemSpeechRecognition.js';

function createFakeRecognitionFactory() {
  const instances = [];

  class FakeSpeechRecognition {
    constructor() {
      this.lang = '';
      this.continuous = false;
      this.interimResults = false;
      this.maxAlternatives = 1;
      this.started = false;
      this.stopped = false;
      this.aborted = false;
      this.onstart = null;
      this.onspeechstart = null;
      this.onspeechend = null;
      this.onresult = null;
      this.onerror = null;
      this.onend = null;
      instances.push(this);
    }

    start() {
      this.started = true;
      queueMicrotask(() => {
        if (!this.aborted && !this.stopped) {
          this.onstart?.();
        }
      });
    }

    stop() {
      this.stopped = true;
      queueMicrotask(() => {
        this.onend?.();
      });
    }

    abort() {
      this.aborted = true;
    }

    emitResult(entries, resultIndex = 0) {
      this.onresult?.({
        resultIndex,
        results: entries.map((entry) => ({
          isFinal: Boolean(entry.isFinal),
          0: { transcript: entry.transcript },
        })),
      });
    }

    emitError(error, triggerEnd = true) {
      this.onerror?.({ error });
      if (triggerEnd) {
        queueMicrotask(() => {
          this.onend?.();
        });
      }
    }

    emitEnd() {
      this.onend?.();
    }
  }

  return { FakeSpeechRecognition, instances };
}

const IOS_SAFARI_NAV = {
  userAgent:
    'Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.3 Mobile/15E148 Safari/604.1',
  platform: 'iPhone',
  maxTouchPoints: 5,
};

const WINDOWS_CHROME_NAV = {
  userAgent:
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36',
  platform: 'Win32',
  maxTouchPoints: 0,
};

test('detects SpeechRecognition, webkitSpeechRecognition, missing API, and Apple-only policy', () => {
  const { FakeSpeechRecognition } = createFakeRecognitionFactory();

  // 1. Standard SpeechRecognition
  const std = detectSystemSpeechSupport({
    SpeechRecognition: FakeSpeechRecognition,
    navigator: IOS_SAFARI_NAV,
  });
  assert.equal(std.supported, true);
  assert.equal(std.apiName, 'SpeechRecognition');
  assert.equal(std.appleDevice, true);

  // 2. Prefixed webkitSpeechRecognition
  const webkit = detectSystemSpeechSupport({
    webkitSpeechRecognition: FakeSpeechRecognition,
    navigator: IOS_SAFARI_NAV,
  });
  assert.equal(webkit.supported, true);
  assert.equal(webkit.apiName, 'webkitSpeechRecognition');

  // 3. Missing API support
  const missing = detectSystemSpeechSupport({ navigator: IOS_SAFARI_NAV }, { appleOnly: true });
  assert.equal(missing.supported, false);
  assert.equal(missing.apiSupported, false);
  assert.equal(missing.appleDevice, true);
  assert.equal(missing.reason, 'unsupported-browser');

  // 4. Apple-only policy blocks Windows/Android even when API exists
  assert.equal(isAppleDevice(IOS_SAFARI_NAV), true);
  assert.equal(isAppleDevice(WINDOWS_CHROME_NAV), false);
  const nonApple = detectSystemSpeechSupport(
    { webkitSpeechRecognition: FakeSpeechRecognition, navigator: WINDOWS_CHROME_NAV },
    { appleOnly: true },
  );
  assert.equal(nonApple.supported, false);
  assert.equal(nonApple.apiSupported, true);
  assert.equal(nonApple.reason, 'unsupported-platform');
});

test('maps catalog languages to BCP-47 tags and never allows auto in System Speech Recognition', () => {
  assert.equal(resolveSpeechRecognitionLang('uk'), 'uk-UA');
  assert.equal(resolveSpeechRecognitionLang('en'), 'en-US');
  assert.equal(resolveSpeechRecognitionLang('uk-UA'), 'uk-UA');
  assert.equal(resolveSpeechRecognitionLang('auto'), null);
  assert.equal(resolveSpeechRecognitionLang(''), null);
  assert.equal(resolveSpeechRecognitionLang(null), null);
  assert.match(SYSTEM_SPEECH_PRIVACY_NOTICE, /Whisper/i);
});

test('streams interim and multiple final fragments in order without duplication and flushes on Stop', async () => {
  const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
  const states = [];
  const interims = [];
  const finals = [];
  let clock = 10_000;

  const session = await startSystemSpeechSession({
    lang: 'uk',
    languageId: 'uk',
    globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
    appleOnly: true,
    now: () => clock,
    tickIntervalMs: 5000,
    onStateChange: (s) => states.push(s),
    onInterimChange: (t) => interims.push(t),
    onFinalResult: (r) => finals.push(r),
  });

  assert.equal(instances.length, 1);
  assert.equal(instances[0].lang, 'uk-UA');
  assert.equal(instances[0].continuous, true);
  assert.equal(instances[0].interimResults, true);

  await Promise.resolve();
  assert.deepEqual(states, ['connecting', 'listening']);

  // Interim result arrives first
  clock = 11_000;
  instances[0].emitResult([{ isFinal: false, transcript: 'Привіт сві' }], 0);
  assert.equal(interims.at(-1), 'Привіт сві');
  assert.equal(finals.length, 0);

  // Final result replaces interim without leaving duplicate interim text
  clock = 12_000;
  instances[0].emitResult([{ isFinal: true, transcript: 'Привіт світ' }], 0);
  assert.equal(finals.length, 1);
  assert.equal(finals[0].text, 'Привіт світ');
  assert.equal(interims.at(-1), '');

  // Re-emitted earlier index from browser is ignored (no duplicate final)
  clock = 12_300;
  instances[0].emitResult(
    [
      { isFinal: true, transcript: 'Привіт світ' },
      { isFinal: true, transcript: 'Як справи' },
    ],
    0,
  );
  assert.equal(finals.length, 2);
  assert.equal(finals[1].text, 'Як справи');

  // Unfinalized trailing interim right before Stop is promoted cleanly so no words are lost
  clock = 14_000;
  instances[0].emitResult(
    [
      { isFinal: true, transcript: 'Привіт світ' },
      { isFinal: true, transcript: 'Як справи' },
      { isFinal: false, transcript: 'Все чудово' },
    ],
    2,
  );
  assert.equal(interims.at(-1), 'Все чудово');

  clock = 15_000;
  await session.stop();

  assert.equal(session.getState(), 'stopped');
  assert.equal(finals.length, 3);
  assert.deepEqual(
    finals.map((f) => f.text),
    ['Привіт світ', 'Як справи', 'Все чудово'],
  );
  assert.equal(interims.at(-1), '');
  // Must NEVER restart after explicit Stop
  await new Promise((r) => setTimeout(r, 40));
  assert.equal(instances.length, 1);
});

test('rejects auto language and unsupported browser cleanly without starting recognition', async () => {
  const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();

  await assert.rejects(
    () =>
      startSystemSpeechSession({
        lang: 'auto',
        globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
        appleOnly: true,
      }),
    /автоматичне визначення мови/i,
  );
  assert.equal(instances.length, 0);

  await assert.rejects(
    () =>
      startSystemSpeechSession({
        lang: 'uk',
        globalObj: { navigator: IOS_SAFARI_NAV },
        appleOnly: true,
      }),
    /недоступне у цьому браузері/i,
  );
});

test('handles microphone permission denied and network loss fatally without restart loop', async () => {
  // 1. Microphone denied
  {
    const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
    const errors = [];
    await startSystemSpeechSession({
      lang: 'uk',
      globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
      appleOnly: true,
      restartDelayMs: 10,
      tickIntervalMs: 5000,
      onFatalError: (err) => errors.push(err),
    });
    instances[0].emitError('not-allowed');
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(errors.length, 1);
    assert.equal(errors[0].code, 'not-allowed');
    assert.equal(errors[0].suggestWhisper, true);
    assert.equal(instances.length, 1);
  }

  // 2. Network loss mid-session preserves already finalized speech and does not loop
  {
    const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
    const finals = [];
    const errors = [];
    await startSystemSpeechSession({
      lang: 'uk',
      globalObj: { SpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
      appleOnly: true,
      restartDelayMs: 10,
      tickIntervalMs: 5000,
      onFinalResult: (r) => finals.push(r),
      onFatalError: (err) => errors.push(err),
    });
    instances[0].emitResult([{ isFinal: true, transcript: 'Перша фраза' }], 0);
    instances[0].emitError('network');
    await new Promise((r) => setTimeout(r, 35));
    assert.deepEqual(
      finals.map((f) => f.text),
      ['Перша фраза'],
    );
    assert.equal(errors.length, 1);
    assert.equal(errors[0].code, 'network');
    assert.equal(errors[0].suggestWhisper, true);
    assert.equal(instances.length, 1);
  }

  assert.equal(mapSystemSpeechError('no-speech').recoverable, true);
  assert.equal(mapSystemSpeechError('language-not-supported').recoverable, false);
});

test('performs controlled fresh-instance restart after pause, deduplicates across restart, and caps infinite empty restarts', async () => {
  const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
  const states = [];
  const finals = [];
  const autoStops = [];
  let clock = 50_000;

  const session = await startSystemSpeechSession({
    lang: 'uk',
    globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
    appleOnly: true,
    restartDelayMs: 15,
    maxConsecutiveEmptyRestarts: 2,
    dedupWindowMs: 1500,
    tickIntervalMs: 5000,
    now: () => clock,
    onStateChange: (s) => states.push(s),
    onFinalResult: (r) => finals.push(r),
    onAutoStopped: (reason) => autoStops.push(reason),
  });

  try {
    await Promise.resolve();
    instances[0].emitResult([{ isFinal: true, transcript: 'Фраза до паузи' }], 0);

    // Safari ends unexpectedly after a silence pause (with recoverable no-speech)
    instances[0].emitError('no-speech', true);
    await new Promise((r) => setTimeout(r, 40));

    assert.equal(instances.length, 2, 'should spawn a fresh SpeechRecognition instance on restart');
    assert.ok(states.includes('restarting'));

    // Duplicate echo right after restart within dedup window is ignored
    clock += 400;
    instances[1].emitResult([{ isFinal: true, transcript: 'Фраза до паузи' }], 0);
    assert.equal(finals.length, 1);

    // New speech continues cleanly
    clock += 1000;
    instances[1].emitResult(
      [
        { isFinal: true, transcript: 'Фраза до паузи' },
        { isFinal: true, transcript: 'Фраза після паузи' },
      ],
      1,
    );
    assert.deepEqual(
      finals.map((f) => f.text),
      ['Фраза до паузи', 'Фраза після паузи'],
    );

    // Repeated empty unexpected ends hit the circuit breaker instead of looping forever
    instances[1].emitEnd(); // instanceHadResult=true -> consecutiveEmptyRestarts=0 -> restarts (#3)
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(instances.length, 3);

    instances[2].emitEnd(); // empty #1 -> restarts (#4)
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(instances.length, 4);

    instances[3].emitEnd(); // empty #2 -> restarts (#5)
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(instances.length, 5);

    instances[4].emitEnd(); // empty #3 > max(2) -> auto-stops cleanly!
    await new Promise((r) => setTimeout(r, 35));
    assert.equal(instances.length, 5);
    assert.equal(session.getState(), 'stopped');
    assert.equal(autoStops.length, 1);
  } finally {
    await session.abort();
  }
});

test('prevents concurrent overlapping system sessions and allows clean repeated Live sessions', async () => {
  const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
  const finals1 = [];
  const finals2 = [];

  const session1 = await startSystemSpeechSession({
    lang: 'uk',
    globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
    appleOnly: true,
    tickIntervalMs: 5000,
    onFinalResult: (r) => finals1.push(r),
  });

  // Attempting to launch a second simultaneous session is rejected cleanly
  await assert.rejects(
    () =>
      startSystemSpeechSession({
        lang: 'uk',
        globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
        appleOnly: true,
      }),
    /ще активна/i,
  );

  instances[0].emitResult([{ isFinal: true, transcript: 'Сесія один' }], 0);
  await session1.stop();
  assert.deepEqual(
    finals1.map((f) => f.text),
    ['Сесія один'],
  );

  // Second session starts completely fresh with zero leftovers from session 1
  const session2 = await startSystemSpeechSession({
    lang: 'en',
    globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
    appleOnly: true,
    tickIntervalMs: 5000,
    onFinalResult: (r) => finals2.push(r),
  });
  assert.equal(session2.lang, 'en-US');
  instances[1].emitResult([{ isFinal: true, transcript: 'Session two' }], 0);
  await session2.stop();
  assert.deepEqual(
    finals2.map((f) => f.text),
    ['Session two'],
  );
  assert.equal(finals1.length, 1);
});

test('splits iOS Safari single-block continuous transcript into real timed segments by pauses and sentences', async () => {
  // Direct unit check on splitTimedTranscript
  const directCues = splitTimedTranscript(
    'Привіт як справи сьогодні гарна погода завтра поїдемо гуляти',
    [0.5, 0.9, 1.3, 3.8, 4.3, 4.8, 7.6, 8.1, 8.6],
    0.5,
    9.0,
  );
  assert.equal(directCues.length, 3);
  assert.equal(directCues[0].text, 'Привіт як справи');
  assert.equal(directCues[0].startSeconds, 0.5);
  assert.equal(directCues[1].text, 'сьогодні гарна погода');
  assert.equal(directCues[1].startSeconds, 3.8);
  assert.equal(directCues[2].text, 'завтра поїдемо гуляти');
  assert.equal(directCues[2].startSeconds, 7.6);

  // End-to-end iOS Safari simulation: entire speech stays in ONE interim results[0] until Stop
  const { FakeSpeechRecognition, instances } = createFakeRecognitionFactory();
  const finals = [];
  let clock = 100_000;

  const session = await startSystemSpeechSession({
    lang: 'uk',
    languageId: 'uk',
    globalObj: { webkitSpeechRecognition: FakeSpeechRecognition, navigator: IOS_SAFARI_NAV },
    appleOnly: true,
    now: () => clock,
    tickIntervalMs: 5000,
    onFinalResult: (r) => finals.push(r),
  });

  await Promise.resolve();
  clock = 101_000;
  instances[0].emitResult([{ isFinal: false, transcript: 'Перше речення тут.' }], 0);
  clock = 104_500;
  instances[0].emitResult([{ isFinal: false, transcript: 'Перше речення тут. Друге речення після паузи.' }], 0);
  clock = 108_200;
  instances[0].emitResult(
    [{ isFinal: false, transcript: 'Перше речення тут. Друге речення після паузи. І третє в кінці.' }],
    0,
  );
  clock = 109_500;
  await session.stop();

  assert.equal(finals.length, 3);
  assert.equal(finals[0].text, 'Перше речення тут.');
  assert.equal(finals[0].startSeconds, 1);
  assert.equal(finals[1].text, 'Друге речення після паузи.');
  assert.equal(finals[1].startSeconds, 4.5);
  assert.equal(finals[2].text, 'І третє в кінці.');
  assert.equal(finals[2].startSeconds, 8.2);
});
