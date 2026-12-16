/**
 * Lightweight Multilingual Whisper Byte-Level BPE Tokenizer (Zero AutoTokenizer / Zero transformers.js).
 *
 * Enforces Gate 0 G0-B / Stage 21.5 invariants:
 * - Full multilingual vocabulary: V=51,865 (Small, 99 langs) & V=51,866 (Large-v3 Turbo, 100 langs incl. <|yue|>=50358).
 * - Proper special token offsets (+1 for Turbo timestamps & task tokens).
 * - Streaming byte-level UTF-8 decoding (Uint8Array -> TextDecoder('utf-8', { stream: true }))
 *   so split multi-byte Cyrillic BPE tokens (e.g. [0x20, 0xD0] + [0x9F]) NEVER corrupt into U+FFFD!
 * - Builds the exact static suppression bitmask (ceil(V_pad/32) u32 words = 6,496 B)
 *   and respects pos=0 lang=auto exception (skipStaticMask=true).
 */

/**
 * Exact GPT-2 / OpenAI Whisper reversible byte-to-unicode mapping (256 entries).
 */
export function buildWhisperByteMaps() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b); // '!'..'~'
  for (let b = 161; b <= 172; b++) bs.push(b); // '¡'..'¬'
  for (let b = 174; b <= 255; b++) bs.push(b); // '®'..'ÿ'

  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }

  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCodePoint(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildWhisperByteMaps();

/**
 * Official Whisper language code list (99 languages for Small/v2 + 'yue' at index 99 for Large-v3 Turbo).
 */
export const WHISPER_LANGUAGE_CODES_V2 = Object.freeze([
  'en', 'zh', 'de', 'es', 'ru', 'ko', 'fr', 'ja', 'pt', 'tr', 'pl', 'ca', 'nl', 'ar', 'sv', 'it',
  'id', 'hi', 'fi', 'vi', 'he', 'uk', 'el', 'ms', 'cs', 'ro', 'da', 'hu', 'ta', 'no', 'th', 'ur',
  'hr', 'bg', 'lt', 'la', 'mi', 'ml', 'cy', 'sk', 'te', 'fa', 'lv', 'bn', 'sr', 'az', 'sl', 'kn',
  'et', 'mk', 'br', 'eu', 'is', 'hy', 'ne', 'mn', 'bs', 'kk', 'sq', 'sw', 'gl', 'mr', 'pa', 'si',
  'km', 'sn', 'yo', 'so', 'af', 'oc', 'ka', 'be', 'tg', 'sd', 'gu', 'am', 'yi', 'lo', 'uz', 'fo',
  'ht', 'ps', 'tk', 'nn', 'mt', 'sa', 'lb', 'my', 'bo', 'tl', 'mg', 'as', 'tt', 'haw', 'ln', 'ha',
  'ba', 'jw', 'su',
]);

export const WHISPER_LANGUAGE_CODES_V3 = Object.freeze([
  ...WHISPER_LANGUAGE_CODES_V2,
  'yue', // Token 50358 in Whisper Large-v3 / Large-v3 Turbo!
]);

export function encodeUtf8ToWhisperBpePiece(text) {
  const bytes = new TextEncoder().encode(text);
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += BYTE_TO_CHAR[bytes[i]];
  }
  return out;
}

export function decodeWhisperBpePieceToBytes(piece) {
  const bytes = [];
  for (const ch of piece) {
    const b = CHAR_TO_BYTE.get(ch);
    if (b === undefined) {
      // Fallback for raw UTF-8 text tokens if provided directly
      const fallback = new TextEncoder().encode(ch);
      for (const fb of fallback) bytes.push(fb);
    } else {
      bytes.push(b);
    }
  }
  return new Uint8Array(bytes);
}

/**
 * Builds the static suppression bitmask (Uint32Array of length ceil(vocabSizePadded / 32)).
 * Sets bit=1 for tokens that must be suppressed during text generation (e.g., special tokens
 * other than EOT/timestamps when timestamps disabled, language tokens, SOT, task tokens).
 *
 * IMPORTANT: On pos=0 in lang=auto mode, this bitmask MUST be bypassed (skipStaticMask=true)
 * because language tokens (langStart..langEndExclusive-1) are suppressed during normal generation!
 */
export function buildStaticSuppressionBitmask(cfg, extraSuppressIds = [], { suppressTimestamps = true } = {}) {
  const numWords = Math.ceil(cfg.vocabSizePadded / 32);
  const mask = new Uint32Array(numWords);
  const st = cfg.specialTokens;

  const setBit = (id) => {
    if (id >= 0 && id < cfg.vocabSizePadded) {
      mask[id >>> 5] |= (1 << (id & 31)) >>> 0;
    }
  };

  // Suppress SOT, all language tokens, translate/transcribe/startof* during text generation
  setBit(st.sot);
  for (let id = st.langStart; id < st.langEndExclusive; id++) setBit(id);
  setBit(st.translate);
  setBit(st.transcribe);
  setBit(st.startOfLm);
  setBit(st.startOfPrev);
  setBit(st.noSpeech);
  setBit(st.noTimestamps);

  // Suppress timestamp tokens [timestampBegin .. vocabSize-1] when decoding with <|notimestamps|>
  if (suppressTimestamps && Number.isInteger(st.timestampBegin)) {
    for (let id = st.timestampBegin; id < cfg.vocabSize; id++) setBit(id);
  }

  // Also suppress out-of-vocab padding rows (defense-in-depth alongside explicit idx < V guard)
  for (let id = cfg.vocabSize; id < cfg.vocabSizePadded; id++) setBit(id);

  for (const id of extraSuppressIds) setBit(id);
  return mask;
}

export class WhisperTokenizer {
  constructor(cfg, { idToPiece = null, languageCodes = null } = {}) {
    this.cfg = cfg;
    this.idToPiece = idToPiece ?? new Map();
    const defaultLangs = cfg.numLanguages >= 100
      ? WHISPER_LANGUAGE_CODES_V3
      : WHISPER_LANGUAGE_CODES_V2;
    this.languageCodes = languageCodes ?? defaultLangs.slice(0, cfg.numLanguages);

    this.langToId = new Map();
    this.idToLang = new Map();
    for (let i = 0; i < this.languageCodes.length; i++) {
      const id = cfg.specialTokens.langStart + i;
      this.langToId.set(this.languageCodes[i], id);
      this.idToLang.set(id, this.languageCodes[i]);
    }
  }

  /**
   * Loads vocabulary from standard Hugging Face Whisper tokenizer.json object.
   */
  static fromTokenizerJson(cfg, tokenizerJson, generationConfig = null) {
    const idToPiece = new Map();
    const vocab = tokenizerJson?.model?.vocab;
    if (vocab && typeof vocab === 'object') {
      for (const [piece, id] of Object.entries(vocab)) {
        idToPiece.set(Number(id), piece);
      }
    }
    const added = tokenizerJson?.added_tokens;
    if (Array.isArray(added)) {
      for (const item of added) {
        idToPiece.set(Number(item.id), String(item.content));
      }
    }

    let languageCodes = null;
    if (generationConfig?.lang_to_id && typeof generationConfig.lang_to_id === 'object') {
      const entries = Object.entries(generationConfig.lang_to_id)
        .map(([tag, id]) => [tag.replace(/^<\|/, '').replace(/\|>$/, ''), Number(id)])
        .sort((a, b) => a[1] - b[1]);
      languageCodes = entries.map(([code]) => code);
    }

    return new WhisperTokenizer(cfg, { idToPiece, languageCodes });
  }

  isSpecialToken(id) {
    return id >= this.cfg.specialTokens.eot;
  }

  getLanguageTokenId(langCode) {
    const id = this.langToId.get(langCode);
    if (id == null) {
      throw new Error(`Language "${langCode}" is not present in model "${this.cfg.id}"`);
    }
    return id;
  }

  getLanguageCodeFromTokenId(tokenId) {
    return this.idToLang.get(tokenId) ?? null;
  }

  /**
   * Builds initial Whisper decoder prompt tokens.
   * For language='auto', returns [SOT] and lets pos=0 select the language token dynamically.
   */
  buildPromptPrefix({ language = 'auto', task = 'transcribe', noTimestamps = true } = {}) {
    const st = this.cfg.specialTokens;
    const taskId = task === 'translate' ? st.translate : st.transcribe;
    if (language === 'auto') {
      return {
        mode: 'auto',
        initialTokens: [st.sot],
        postLanguageTokens: noTimestamps ? [taskId, st.noTimestamps] : [taskId],
      };
    }
    const langId = this.getLanguageTokenId(language);
    return {
      mode: 'fixed',
      initialTokens: noTimestamps
        ? [st.sot, langId, taskId, st.noTimestamps]
        : [st.sot, langId, taskId],
      postLanguageTokens: [],
    };
  }

  /**
   * Creates a stateful streaming UTF-8 token decoder.
   * Accumulates raw BPE bytes across tokens so split Cyrillic/UTF-8 sequences never emit U+FFFD!
   */
  createStreamDecoder({ skipSpecialTokens = true } = {}) {
    const utf8 = new TextDecoder('utf-8', { fatal: false });
    const idToPiece = this.idToPiece;
    const isSpecial = (id) => this.isSpecialToken(id);

    return {
      pushToken(tokenId) {
        if (skipSpecialTokens && isSpecial(tokenId)) {
          return '';
        }
        const piece = idToPiece.get(tokenId);
        if (piece == null) return '';
        const bytes = decodeWhisperBpePieceToBytes(piece);
        return utf8.decode(bytes, { stream: true });
      },
      flush() {
        return utf8.decode(new Uint8Array(0), { stream: false });
      },
    };
  }

  /**
   * Decodes a full token sequence cleanly using streaming byte-level UTF-8 assembly.
   */
  decode(tokenIds, { skipSpecialTokens = true } = {}) {
    const stream = this.createStreamDecoder({ skipSpecialTokens });
    let out = '';
    for (const id of tokenIds) {
      out += stream.pushToken(id);
    }
    out += stream.flush();
    return out;
  }
}

/**
 * Computes dynamic banned token IDs for no_repeat_ngram_size (matches Whisper anti-loop guard).
 */
export function computeNoRepeatNgramBannedIds(generatedTokens, ngramSize = 3, maxBanned = 64) {
  if (ngramSize <= 1 || generatedTokens.length < ngramSize) return [];
  const prefixLen = ngramSize - 1;
  const tailStart = generatedTokens.length - prefixLen;
  const banned = new Set();

  for (let i = 0; i <= generatedTokens.length - ngramSize; i++) {
    let match = true;
    for (let j = 0; j < prefixLen; j++) {
      if (generatedTokens[i + j] !== generatedTokens[tailStart + j]) {
        match = false;
        break;
      }
    }
    if (match) {
      banned.add(generatedTokens[i + prefixLen]);
      if (banned.size >= maxBanned) break;
    }
  }
  return Array.from(banned);
}
