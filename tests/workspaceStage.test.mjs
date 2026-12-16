import assert from 'node:assert/strict';
import test from 'node:test';
import { copyTextWithFallback } from '../src/ui/clipboard.js';
import {
  computeOfflineReadiness,
  estimateWaitHint,
  extractPartialPreviewSnippet,
  formatCompactConfigSummary,
  formatConfigStatusParts,
  formatMediaDuration,
  formatModelOptionLabel,
  formatProgressDisplay,
  formatRemainingMinutesHint,
  humanizeWorkerStep,
  resolveResultNavigation,
  resolveStopTranscriptionOutcome,
  resolveWorkspaceStage,
  shouldHighlightSettings,
} from '../src/ui/workspaceStage.js';

test('resolves progressive-disclosure workspace stages and allows returning to a saved result after New', () => {
  assert.equal(resolveWorkspaceStage({ activity: 'idle', hasTranscript: false }), 'ready');
  assert.equal(resolveWorkspaceStage({ activity: 'loading-model', hasTranscript: false }), 'preparing');
  assert.equal(resolveWorkspaceStage({ activity: 'clearing-cache', hasTranscript: false }), 'preparing');
  assert.equal(resolveWorkspaceStage({ activity: 'recording', hasTranscript: false }), 'recording');
  assert.equal(resolveWorkspaceStage({ activity: 'live', hasTranscript: true }), 'live');
  assert.equal(resolveWorkspaceStage({ activity: 'preparing-audio', hasTranscript: false }), 'transcribing');
  assert.equal(resolveWorkspaceStage({ activity: 'transcribing', hasTranscript: false }), 'transcribing');
  assert.equal(resolveWorkspaceStage({ activity: 'idle', hasTranscript: true, viewingResult: true }), 'result');
  assert.equal(resolveWorkspaceStage({ activity: 'idle', hasTranscript: true, viewingResult: false }), 'ready');
});

test('resolves result back navigation to return users to History, reverse-Live, or Home', () => {
  assert.deepEqual(resolveResultNavigation('history'), {
    backLabel: 'Історія',
    exitMode: 'pop-to-history',
  });
  assert.deepEqual(resolveResultNavigation('live'), {
    backLabel: 'Новий запис',
    exitMode: 'reverse-live',
  });
  assert.deepEqual(resolveResultNavigation('file'), {
    backLabel: 'Новий запис',
    exitMode: 'pop-to-home',
  });
  assert.deepEqual(resolveResultNavigation(), {
    backLabel: 'Новий запис',
    exitMode: 'pop-to-home',
  });
});

test('formats clean non-technical model option labels for Settings dropdown', () => {
  assert.equal(
    formatModelOptionLabel({ label: 'Small · 244M · ПК', cached: false, risky: false }),
    'Small',
  );
  assert.equal(
    formatModelOptionLabel({ label: 'Small · 244M · ПК', cached: true, risky: false }),
    '✓ Small',
  );
  assert.equal(
    formatModelOptionLabel({ label: 'Large-v3 Turbo UK · 809M · ПК', cached: false, risky: true }),
    'Large-v3 Turbo UK · важка',
  );
  assert.equal(
    formatModelOptionLabel({ label: 'Medium · 769M', cached: true, risky: true }),
    '✓ Medium · важка',
  );
});

test('formats two-line and compact config summary using GPU/CPU and explicit language label', () => {
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Автоматично',
      devicePreference: 'auto',
      platform: 'desktop',
      webgpuAvailable: true,
    }),
    {
      modelEngine: 'Small · GPU',
      languageLine: 'Мова: Авто',
    },
  );
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Ukrainian (uk)',
      devicePreference: 'auto',
      platform: 'ios',
      webgpuAvailable: false,
    }),
    {
      modelEngine: 'Small · CPU',
      languageLine: 'Мова: Ukrainian',
    },
  );
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Автоматично',
      devicePreference: 'auto',
      platform: 'ios',
      webgpuAvailable: true,
      hybridGpuSplitActive: true,
    }),
    {
      modelEngine: 'Small · GPU',
      languageLine: 'Мова: Авто',
    },
  );
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Автоматично',
      devicePreference: 'wasm',
      platform: 'ios',
      webgpuAvailable: true,
      hybridGpuSplitActive: false,
    }),
    {
      modelEngine: 'Small · CPU',
      languageLine: 'Мова: Авто',
    },
  );
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Ukrainian (uk)',
      devicePreference: 'auto',
      platform: 'ios',
      webgpuAvailable: false,
      liveEngine: 'system',
      systemSpeechAvailable: true,
    }),
    {
      modelEngine: 'Системний',
      languageLine: 'Мова: Ukrainian',
    },
  );
  assert.deepEqual(
    formatConfigStatusParts({
      modelLabel: 'Small · 244M (рекомендовано)',
      languageLabel: 'Автоматично',
      devicePreference: 'auto',
      platform: 'ios',
      webgpuAvailable: false,
      liveEngine: 'system',
      systemSpeechAvailable: true,
    }),
    {
      modelEngine: 'Системний',
      languageLine: 'Мова: оберіть для запису',
    },
  );
  assert.equal(
    formatCompactConfigSummary({
      modelLabel: 'Large-v3 Turbo · 809M',
      languageLabel: 'Авто (визначати автоматично)',
      devicePreference: 'wasm',
      platform: 'desktop',
      webgpuAvailable: true,
    }),
    'Large-v3 Turbo · CPU · Мова: Авто',
  );
});

test('separates model download progress from transcription progress and never fabricates percentages', () => {
  assert.deepEqual(
    formatProgressDisplay({
      activity: 'transcribing',
      progress: 72.4,
      progressSource: 'model-download',
      modelName: 'Small · 244M · ПК',
    }),
    { phase: 'preparing', label: 'Завантажую модель Small', stepDetail: '', percent: 72 },
  );

  assert.deepEqual(
    formatProgressDisplay({
      activity: 'loading-model',
      progress: null,
      progressSource: null,
      modelName: 'Tiny · 39M · телефон',
    }),
    { phase: 'preparing', label: 'Завантажую модель Tiny', stepDetail: '', percent: null },
  );

  assert.deepEqual(
    formatProgressDisplay({ activity: 'preparing-audio', progress: null, progressSource: null }),
    { phase: 'processing', label: 'Обробка аудіо…', stepDetail: 'Читаю аудіозапис', percent: null },
  );

  assert.deepEqual(
    formatProgressDisplay({
      activity: 'transcribing',
      progress: 45,
      progressSource: 'transcription',
      workerStatus: 'Розпізнавання мовлення',
    }),
    { phase: 'transcribing', label: 'Розпізнавання', stepDetail: 'Перетворюю голос на текст', percent: 45 },
  );

  assert.deepEqual(
    formatProgressDisplay({
      activity: 'transcribing',
      progress: null,
      progressSource: null,
      workerStatus: 'Визначення мови сегмента 2 з 4',
    }),
    { phase: 'transcribing', label: 'Розпізнавання…', stepDetail: 'Визначаю мову (2 з 4)', percent: null },
  );
});

test('humanizes Worker sub-steps cleanly for both single-pass and windowed long files', () => {
  assert.equal(humanizeWorkerStep('Визначення мовленнєвих реплік'), 'Шукаю мовлення у записі');
  assert.equal(humanizeWorkerStep('Визначення мови сегмента 1 з 3'), 'Визначаю мову (1 з 3)');

  // Windowed mode hides repetitive segment counts while keeping clear activity labels
  assert.equal(
    humanizeWorkerStep('Визначення мови сегмента 2 з 5', { windowed: true }),
    'Визначаю мову аудіо сегмента',
  );
  assert.equal(
    humanizeWorkerStep('Розпізнавання сегмента 1 з 3 · WebGPU-профіль', { windowed: true }),
    'Розшифровую сегмент',
  );
  assert.equal(
    humanizeWorkerStep('Auto: мову визначено для 5 фрагментів; об’єднано до 2', { windowed: true }),
    'Розшифровую сегмент',
  );

  // Windowed progress display keeps global % and clean windowed step text
  assert.deepEqual(
    formatProgressDisplay({
      activity: 'transcribing',
      progress: 35.4,
      progressSource: 'transcription',
      workerStatus: 'Визначення мови сегмента 1 з 4',
      windowed: true,
    }),
    {
      phase: 'transcribing',
      label: 'Розпізнавання',
      stepDetail: 'Визначаю мову аудіо сегмента',
      percent: 35,
    },
  );

  assert.equal(formatRemainingMinutesHint(null), '');
  assert.equal(formatRemainingMinutesHint(42), 'Залишилось менше хвилини');
  assert.equal(formatRemainingMinutesHint(65), 'Залишилось приблизно 2 хв');
  assert.equal(formatRemainingMinutesHint(540), 'Залишилось приблизно 9 хв');

  assert.equal(formatMediaDuration(null), '');
  assert.equal(formatMediaDuration(0.4), '< 1 с');
  assert.equal(formatMediaDuration(51), '51 с');
  assert.equal(formatMediaDuration(59.7), '1 хв');
  assert.equal(formatMediaDuration(120), '2 хв');
  assert.equal(formatMediaDuration(135), '2 хв 15 с');
  assert.equal(formatMediaDuration(2389.9), '40 хв');
  assert.equal(formatMediaDuration(3590), '1 год');
  assert.equal(formatMediaDuration(4500), '1 год 15 хв');

  assert.equal(
    estimateWaitHint({ durationSeconds: 50, platform: 'desktop', devicePreference: 'auto', webgpuAvailable: true, modelId: 'whisper-small-multilingual' }),
    'Займе кілька секунд',
  );
  assert.equal(
    estimateWaitHint({ durationSeconds: 2390, platform: 'desktop', devicePreference: 'auto', webgpuAvailable: true, modelId: 'whisper-large-v3-turbo' }),
    'Триватиме кілька хвилин',
  );
  assert.equal(
    estimateWaitHint({ durationSeconds: 51, platform: 'ios', devicePreference: 'auto', webgpuAvailable: false, modelId: 'whisper-small-multilingual' }),
    'Триватиме кілька хвилин',
  );
});

test('marks app offline-ready only when SW, local shell/VAD assets, and full model runtime assets are cached', () => {
  assert.equal(
    computeOfflineReadiness({ swStatus: 'ready', shellAssetsReady: false, selectedModelOfflineReady: true }),
    false,
  );
  assert.equal(
    computeOfflineReadiness({ swStatus: 'ready', shellAssetsReady: true, selectedModelOfflineReady: false }),
    false,
  );
  assert.equal(
    computeOfflineReadiness({ swStatus: 'installing', shellAssetsReady: true, selectedModelOfflineReady: true }),
    false,
  );
  assert.equal(
    computeOfflineReadiness({ swStatus: 'ready', shellAssetsReady: true, selectedModelOfflineReady: true }),
    true,
  );
});

test('highlights settings icon only when cache is blocked or local CA guide is needed', () => {
  assert.equal(shouldHighlightSettings({ cacheAccessible: true, showCertGuide: false }), false);
  assert.equal(shouldHighlightSettings({ cacheAccessible: false, showCertGuide: false }), true);
  assert.equal(shouldHighlightSettings({ cacheAccessible: true, showCertGuide: true }), true);
});

test('copies transcript via Clipboard API and falls back to execCommand when clipboard API fails', async () => {
  let written = '';
  const modern = await copyTextWithFallback('Привіт', {
    clipboard: {
      writeText: async (text) => {
        written = text;
      },
    },
    doc: null,
  });
  assert.deepEqual(modern, { ok: true, method: 'clipboard' });
  assert.equal(written, 'Привіт');

  let removed = false;
  const fallback = await copyTextWithFallback('Резервне копіювання', {
    clipboard: {
      writeText: async () => {
        throw new Error('NotAllowedError');
      },
    },
    doc: {
      createElement: () => ({
        value: '',
        style: {},
        setAttribute: () => {},
        focus: () => {},
        select: () => {},
        setSelectionRange: () => {},
      }),
      body: {
        appendChild: () => {},
        removeChild: () => {
          removed = true;
        },
      },
      execCommand: (cmd) => cmd === 'copy',
    },
  });
  assert.deepEqual(fallback, { ok: true, method: 'execCommand' });
  assert.equal(removed, true);

  const manual = await copyTextWithFallback('Без доступу', { clipboard: null, doc: null });
  assert.deepEqual(manual, { ok: false, method: 'manual' });
});

test('extracts a clean tail snippet for the borderless faded partial preview', () => {
  assert.equal(extractPartialPreviewSnippet(''), '');
  assert.equal(extractPartialPreviewSnippet('   \n  '), '');
  assert.equal(extractPartialPreviewSnippet('Коротка   фраза\nз переносом.'), 'Коротка фраза з переносом.');

  const longText =
    'Перше речення інтерв’ю для перевірки того, як обрізається довгий текст у напівпрозорому прев’ю внизу екрана під котом.';
  const snippet = extractPartialPreviewSnippet(longText, 55);
  assert.equal(snippet.startsWith('…'), true);
  assert.equal(snippet.length <= 56, true);
  assert.equal(snippet.endsWith('під котом.'), true);
});

test('preserves already-transcribed partial segments on Stop and handles empty Stop cleanly', () => {
  const withPartial = resolveStopTranscriptionOutcome({
    partialText: '  Перша фраза\nДруга фраза  ',
    partialSegments: [
      { start: 0, end: 3, text: 'Перша фраза' },
      { start: 3, end: 4, text: '   ' },
      { start: 4, end: 8, text: 'Друга фраза' },
    ],
  });
  assert.equal(withPartial.hasPartial, true);
  assert.equal(withPartial.text, 'Перша фраза\nДруга фраза');
  assert.equal(withPartial.segments.length, 2);
  assert.match(withPartial.notice, /збережено/i);

  const withoutPartial = resolveStopTranscriptionOutcome({
    partialText: '   ',
    partialSegments: [],
  });
  assert.equal(withoutPartial.hasPartial, false);
  assert.equal(withoutPartial.text, '');
  assert.deepEqual(withoutPartial.segments, []);
  assert.match(withoutPartial.notice, /зупинено/i);
});
