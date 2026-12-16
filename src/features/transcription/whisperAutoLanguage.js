/**
 * Transformers.js currently forces English when Whisper's language is unset.
 * Whisper can choose a language itself when generation starts at the
 * start-of-transcript token, so let the decoder produce its language token.
 *
 * This small adapter is isolated because it works around a Transformers.js
 * implementation gap and should be removed when upstream supports auto LID.
 *
 * @param {unknown} model
 */
export function enableWhisperAutoLanguage(model) {
  if (
    model === null ||
    (typeof model !== 'object' && typeof model !== 'function')
  ) {
    throw new Error('Модель Whisper не надає сумісний декодер для автовизначення мови.');
  }

  const decoder = /** @type {{ config?: { decoder_start_token_id?: number }; _retrieve_init_tokens?: (config: Record<string, unknown>) => number[] }} */ (model);
  const retrieveInitialTokens = decoder._retrieve_init_tokens;
  if (typeof retrieveInitialTokens !== 'function') {
    throw new Error('Ця версія Transformers.js не підтримує налаштування автовизначення мови Whisper.');
  }

  decoder._retrieve_init_tokens = function (config) {
    if (config.is_multilingual && !config.language) {
      const startToken = config.decoder_start_token_id ?? this.config?.decoder_start_token_id;
      if (!Number.isInteger(startToken)) {
        throw new Error('Whisper не надав початковий токен для автовизначення мови.');
      }
      return [/** @type {number} */ (startToken)];
    }

    return retrieveInitialTokens.call(this, config);
  };
}
