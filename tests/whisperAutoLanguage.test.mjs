import assert from 'node:assert/strict';
import test from 'node:test';

import { enableWhisperAutoLanguage } from '../src/features/transcription/whisperAutoLanguage.js';

test('lets multilingual Whisper predict its language when Auto is selected', () => {
  const model = {
    _retrieve_init_tokens(config) {
      return [config.decoder_start_token_id, 50259, 50358, 50363];
    },
  };

  enableWhisperAutoLanguage(model);

  assert.deepEqual(model._retrieve_init_tokens({
    is_multilingual: true,
    language: null,
    decoder_start_token_id: 50258,
  }), [50258]);
});

test('keeps explicitly selected languages and tasks on the upstream token path', () => {
  const model = {
    _retrieve_init_tokens(config) {
      return [config.decoder_start_token_id, config.languageToken, config.taskToken];
    },
  };

  enableWhisperAutoLanguage(model);

  assert.deepEqual(model._retrieve_init_tokens({
    is_multilingual: true,
    language: 'ukrainian',
    decoder_start_token_id: 50258,
    languageToken: 50268,
    taskToken: 50358,
  }), [50258, 50268, 50358]);
});

test('fails clearly if a future Transformers.js model lacks the decoder hook', () => {
  assert.throws(() => enableWhisperAutoLanguage({}), /не підтримує налаштування автовизначення мови/);
});

test('supports the callable model objects returned by Transformers.js pipelines', () => {
  const model = Object.assign(() => {}, {
    config: { decoder_start_token_id: 50258 },
    _retrieve_init_tokens(config) {
      return [config.decoder_start_token_id, 50259];
    },
  });

  enableWhisperAutoLanguage(model);

  assert.deepEqual(model._retrieve_init_tokens({
    is_multilingual: true,
    language: null,
  }), [50258]);
});

test('uses the model config start token when the generation config omits it', () => {
  const model = Object.assign(() => {}, {
    config: { decoder_start_token_id: 50258 },
    _retrieve_init_tokens(config) {
      return [config.decoder_start_token_id];
    },
  });

  enableWhisperAutoLanguage(model);

  assert.deepEqual(model._retrieve_init_tokens({ is_multilingual: true, language: null }), [50258]);
});
