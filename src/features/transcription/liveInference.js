/** Recognizes Transformers.js empty-decode failures when Whisper emits zero text tokens. */
export function isEmptyDecoderOutputError(error) {
  const message = error instanceof Error ? error.message : String(error ?? '');
  return /token_ids must be a non-empty array of integers/i.test(message);
}

/** Releases an active Transformers.js pipeline or model session without throwing on failure. */
export async function disposePipelineSafely(pipelinePromise) {
  if (!pipelinePromise) return false;
  try {
    const instance = await pipelinePromise;
    if (instance && typeof instance.dispose === 'function') {
      await instance.dispose();
      return true;
    }
    if (instance?.model && typeof instance.model.dispose === 'function') {
      await instance.model.dispose();
      return true;
    }
  } catch {
    // Ignore errors from a failed or already-disposed pipeline.
  }
  return false;
}

/**
 * Resolves an explicit Whisper language before full Live decoding so Whisper
 * always receives `<|lang|><|transcribe|><|notimestamps|>` init tokens.
 * Reuses the cached utterance language across repeated interim previews.
 */
export async function resolveLiveSegmentLanguage({
  requestedLanguage,
  utteranceId,
  isInterim,
  cachedUtterance,
  probeLanguage,
}) {
  if (requestedLanguage) {
    return { language: requestedLanguage, probed: false, fromCache: false };
  }

  if (
    isInterim &&
    cachedUtterance &&
    cachedUtterance.utteranceId === utteranceId &&
    cachedUtterance.language
  ) {
    return { language: cachedUtterance.language, probed: false, fromCache: true };
  }

  const detected = await probeLanguage();
  return { language: detected ?? null, probed: true, fromCache: false };
}
