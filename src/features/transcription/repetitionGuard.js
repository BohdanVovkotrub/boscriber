/**
 * Safe Cyrillic/multilingual BPE n-gram cap: large enough to allow natural 2–3 word
 * Ukrainian repetitions (since each Cyrillic word takes ~2–4 byte-level BPE tokens),
 * while stopping runaway decoder loops.
 */
export const WHISPER_NO_REPEAT_NGRAM_SIZE = 12;

/**
 * Collapses runaway consecutive Whisper hallucination loops (e.g. "Дякую. Дякую. Дякую. Дякую.")
 * while preserving natural speech and intentional 1–2× repetitions ("то любиш природу, якщо любиш природу").
 *
 * Only triggers when the exact same short phrase (1–6 words) repeats 3 or more times consecutively.
 */
export function collapseRepetitionHallucinations(text) {
  const input = String(text ?? '').trim();
  if (!input) return '';

  // 1) Collapse 3+ consecutive identical sentence/clause units separated by punctuation (. ! ? , ;)
  const sentenceTokens = input.match(/[^.!?]+[.!?]*/g) ?? [input];
  const dedupedSentences = [];
  let i = 0;

  while (i < sentenceTokens.length) {
    const rawUnit = sentenceTokens[i].trim();
    if (!rawUnit) {
      i += 1;
      continue;
    }
    const normUnit = normalizeComparisonUnit(rawUnit);
    const wordCount = normUnit ? normUnit.split(' ').length : 0;

    if (normUnit && wordCount >= 1 && wordCount <= 6) {
      let runEnd = i + 1;
      while (runEnd < sentenceTokens.length) {
        const nextNorm = normalizeComparisonUnit(sentenceTokens[runEnd]);
        if (nextNorm === normUnit) {
          runEnd += 1;
        } else {
          break;
        }
      }
      const repeatCount = runEnd - i;
      if (repeatCount >= 3) {
        dedupedSentences.push(rawUnit);
        i = runEnd;
        continue;
      }
    }

    dedupedSentences.push(rawUnit);
    i += 1;
  }

  let result = dedupedSentences.join(' ').replace(/\s+/g, ' ').trim();

  // 2) Collapse 3+ consecutive identical comma/space-separated short tokens inside a single sentence
  //    e.g. "Дякую, дякую, дякую, дякую" or "так так так так"
  result = result.replace(
    /(^|[\s,;:—-])([\p{L}\p{N}''ʼ’-]+(?:\s+[\p{L}\p{N}''ʼ’-]+){0,3})(?:[\s,;]+(?:\2)){2,}(?=$|[\s.,!?;:])/giu,
    '$1$2',
  );

  return result.replace(/\s+([.,!?;:])/g, '$1').replace(/\s+/g, ' ').trim();
}

function normalizeComparisonUnit(unit) {
  return String(unit ?? '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}''ʼ’\s-]+/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}
