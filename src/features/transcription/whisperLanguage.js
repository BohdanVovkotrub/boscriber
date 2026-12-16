/** Returns the first decoder token emitted after Whisper's start token. */
export function extractFirstGeneratedTokenId(output) {
  const sequence = output?.[0]?.tolist?.()
    ?? output?.sequences?.tolist?.()?.[0]
    ?? output?.tolist?.()?.[0]
    ?? (Array.isArray(output?.[0]) ? output[0] : null)
    ?? (Array.isArray(output) && Array.isArray(output[0]) ? output[0] : null);

  if (!Array.isArray(sequence) || sequence.length < 2) return null;
  const tokenId = Number(sequence[1]);
  return Number.isInteger(tokenId) ? tokenId : null;
}

/** Extracts a Whisper language code from its special token, e.g. `<|uk|>`. */
export function parseWhisperLanguageToken(token) {
  if (typeof token !== 'string') return null;
  const match = token.trim().toLowerCase().match(/^<\|([a-z]{2,3})\|>$/);
  return match?.[1] ?? null;
}

export function getWhisperLanguageCode(output, decodeToken) {
  if (typeof decodeToken !== 'function') return null;
  const tokenId = extractFirstGeneratedTokenId(output);
  if (tokenId === null) return null;
  return parseWhisperLanguageToken(decodeToken([tokenId], { skip_special_tokens: false }));
}

/**
 * Computes normalized probabilities over Whisper's language tokens from a
 * single decoder logits vector without extra model passes.
 */
export function extractWhisperLanguageCandidates(logitsData, langToId, limit = 5) {
  if (!logitsData || typeof logitsData.length !== 'number' || !langToId || typeof langToId !== 'object') {
    return [];
  }
  if (!Number.isInteger(limit) || limit < 1) {
    throw new RangeError('Candidate limit must be a positive integer.');
  }

  const entries = [];
  let maxLogit = Number.NEGATIVE_INFINITY;

  for (const [token, rawTokenId] of Object.entries(langToId)) {
    const language = parseWhisperLanguageToken(token);
    const tokenId = Number(rawTokenId);
    if (!language || !Number.isInteger(tokenId) || tokenId < 0 || tokenId >= logitsData.length) {
      continue;
    }
    const logit = Number(logitsData[tokenId]);
    if (!Number.isFinite(logit)) continue;
    entries.push({ language, logit });
    if (logit > maxLogit) maxLogit = logit;
  }

  if (entries.length === 0) return [];

  let sumExp = 0;
  const weights = entries.map((entry) => {
    const weight = Math.exp(entry.logit - maxLogit);
    sumExp += weight;
    return { language: entry.language, weight };
  });

  if (!Number.isFinite(sumExp) || sumExp <= 0) return [];

  return weights
    .map(({ language, weight }) => ({ language, probability: weight / sumExp }))
    .sort((left, right) => right.probability - left.probability)
    .slice(0, limit);
}
