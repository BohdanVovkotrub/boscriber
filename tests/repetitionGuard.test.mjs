import assert from 'node:assert/strict';
import test from 'node:test';
import {
  collapseRepetitionHallucinations,
  WHISPER_NO_REPEAT_NGRAM_SIZE,
} from '../src/features/transcription/repetitionGuard.js';

test('uses a safe Cyrillic BPE no_repeat_ngram_size to avoid blocking normal 2-3 word Ukrainian phrases', () => {
  assert.ok(WHISPER_NO_REPEAT_NGRAM_SIZE >= 10 && WHISPER_NO_REPEAT_NGRAM_SIZE <= 16);
});

test('collapses 3+ consecutive identical hallucination loops while preserving natural Ukrainian repetitions', () => {
  assert.equal(
    collapseRepetitionHallucinations('Дякую. Дякую. Дякую. Дякую. Дякую. Дякую.'),
    'Дякую.',
  );

  assert.equal(
    collapseRepetitionHallucinations('Дякую, дякую, дякую, дякую! Ідемо далі.'),
    'Дякую! Ідемо далі.',
  );

  assert.equal(
    collapseRepetitionHallucinations('Сонце піднімалося. Продовження буде. Продовження буде. Продовження буде.'),
    'Сонце піднімалося. Продовження буде.',
  );

  // Natural 2x rhetorical repetitions in the user's real test speech MUST remain untouched!
  const naturalSpeech =
    'Якщо любиш рибок, то любиш природу. Якщо любиш природу, то любиш відпочинок на свіжому повітрі.';
  assert.equal(collapseRepetitionHallucinations(naturalSpeech), naturalSpeech);

  // Natural double emphasis ("Ні, ні") MUST remain untouched!
  assert.equal(collapseRepetitionHallucinations('Ні, ні, не треба.'), 'Ні, ні, не треба.');
  assert.equal(collapseRepetitionHallucinations('   '), '');
});
