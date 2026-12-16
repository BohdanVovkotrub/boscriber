import {
  extractFirstGeneratedTokenId,
  extractWhisperLanguageCandidates,
  getWhisperLanguageCode,
  parseWhisperLanguageToken,
} from './whisperLanguage.js';
import {
  collapseRepetitionHallucinations,
  WHISPER_NO_REPEAT_NGRAM_SIZE,
} from './repetitionGuard.js';
import { enableWhisperAutoLanguage } from './whisperAutoLanguage.js';
import { decodeFloat16ToFloat32, encodeFloat32ToFloat16 } from './splitWhisperPlan.js';

/**
 * Bridges an `onnxruntime-web` InferenceSession into `@huggingface/transformers`
 * so `WhisperForConditionalGeneration` can execute with ONLY the decoder session
 * loaded (zero encoder session in RAM) while keeping full native KV-cache,
 * logits processors, suppression tokens, and prompt logic.
 */
export function createOrtSessionBridge(
  ortSession,
  { OrtTensor, TransformersTensor, sessionConfig = {} } = {},
) {
  if (!ortSession || typeof ortSession.run !== 'function') {
    throw new TypeError('Expected a valid ONNX Runtime InferenceSession.');
  }

  const inputTypeByName = new Map();
  if (Array.isArray(ortSession.inputMetadata)) {
    for (const meta of ortSession.inputMetadata) {
      if (meta && typeof meta.name === 'string' && typeof meta.type === 'string') {
        inputTypeByName.set(meta.name, meta.type);
      }
    }
  }

  return {
    inputNames: Array.isArray(ortSession.inputNames) ? ortSession.inputNames : [],
    outputNames: Array.isArray(ortSession.outputNames) ? ortSession.outputNames : [],
    inputMetadata: Array.isArray(ortSession.inputMetadata) ? ortSession.inputMetadata : [],
    outputMetadata: Array.isArray(ortSession.outputMetadata) ? ortSession.outputMetadata : [],
    config: sessionConfig,
    async run(ortFeed) {
      const nativeFeeds = {};
      for (const [key, value] of Object.entries(ortFeed ?? {})) {
        if (OrtTensor && value && typeof value === 'object' && 'type' in value && 'data' in value && 'dims' in value) {
          const expectedType = inputTypeByName.get(key);
          if (expectedType === 'float16' && value.type === 'float32' && value.data instanceof Float32Array) {
            nativeFeeds[key] = new OrtTensor('float16', encodeFloat32ToFloat16(value.data), value.dims);
          } else if (expectedType === 'float32' && value.type === 'float16') {
            const raw = value.data;
            const u16 = raw instanceof Uint16Array
              ? raw
              : new Uint16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
            nativeFeeds[key] = new OrtTensor('float32', decodeFloat16ToFloat32(u16), value.dims);
          } else {
            nativeFeeds[key] = new OrtTensor(value.type, value.data, value.dims);
          }
        } else {
          nativeFeeds[key] = value;
        }
      }

      const rawOutputs = await ortSession.run(nativeFeeds);
      const bridged = {};
      for (const [key, outTensor] of Object.entries(rawOutputs ?? {})) {
        if (TransformersTensor && outTensor && typeof outTensor === 'object' && 'type' in outTensor && 'data' in outTensor && 'dims' in outTensor) {
          // Clone typed array cleanly so disposing the native ORT tensor cannot invalidate JS views.
          const clonedData =
            outTensor.data && typeof outTensor.data.slice === 'function'
              ? outTensor.data.slice()
              : outTensor.data;
          const wrapped = new TransformersTensor(outTensor.type, clonedData, Array.from(outTensor.dims));
          // Mark `ort_tensor` non-enumerable so Transformers.js's `replaceTensors()` leaves
          // `wrapped` intact as a genuine `Tensor` in both browser and Node runtimes without
          // depending on cross-bundle `instanceof ONNX.Tensor` identity.
          if (Object.prototype.hasOwnProperty.call(wrapped, 'ort_tensor')) {
            Object.defineProperty(wrapped, 'ort_tensor', {
              value: wrapped.ort_tensor,
              writable: true,
              configurable: true,
              enumerable: false,
            });
          }
          bridged[key] = wrapped;
          if (typeof outTensor.dispose === 'function') {
            try {
              outTensor.dispose();
            } catch {
              // Ignore already-disposed native tensors.
            }
          }
        } else {
          bridged[key] = outTensor;
        }
      }
      return bridged;
    },
    async release() {
      if (typeof ortSession.release === 'function') {
        await ortSession.release();
      }
    },
  };
}

/**
 * Configures a `WhisperForConditionalGeneration` instance constructed with ONLY
 * `decoder_model_merged` so `model.generate({ input_features, encoder_outputs })`
 * skips encoder execution completely and supports Auto language probing.
 */
export function configureDecoderOnlyWhisperModel(model) {
  if (!model || (typeof model !== 'object' && typeof model !== 'function')) {
    throw new TypeError('Expected a WhisperForConditionalGeneration model instance.');
  }
  const existingParams = Array.isArray(model.forward_params) ? model.forward_params : [];
  if (!existingParams.includes('encoder_outputs')) {
    model.forward_params = [...existingParams, 'encoder_outputs'];
  }
  enableWhisperAutoLanguage(model);
  return model;
}

function extractTokenSequence(generateOutput) {
  const tensor = generateOutput?.sequences ?? generateOutput;
  if (!tensor) return [];
  const raw = tensor.data ?? tensor;
  if (!raw || typeof raw.length !== 'number') return [];
  const ids = [];
  for (let i = 0; i < raw.length; i += 1) {
    ids.push(Number(raw[i]));
  }
  return ids;
}

/**
 * Decodes precomputed `encoder_hidden_states` using a Decoder-only Whisper model.
 * In `Auto` mode (`language === null`), probes language directly on the SAME
 * `encoder_outputs` via a 1-token decoder step (zero duplicate Encoder pass!).
 */
export async function decodeHiddenStateWithModel({
  model,
  tokenizer,
  TransformersTensor,
  hiddenStatesFloat32,
  dims,
  language = null,
  numBeams = 1,
  maxNewTokens = 256,
  noRepeatNgramSize = WHISPER_NO_REPEAT_NGRAM_SIZE,
  streamer = null,
} = {}) {
  if (!(hiddenStatesFloat32 instanceof Float32Array)) {
    throw new TypeError('Expected Float32Array hiddenStatesFloat32.');
  }
  if (!Array.isArray(dims) || dims.length !== 3) {
    throw new TypeError('Expected 3D dims [batch, seqLen, hiddenSize].');
  }

  const encoderOutputs = new TransformersTensor('float32', hiddenStatesFloat32, dims);
  // 4-byte placeholder satisfies WhisperForConditionalGeneration.generate() batch_size check
  // (`model_inputs[model_input_name].dims.at(0)`) while `encoder_outputs` bypasses encoder_forward.
  const dummyInputFeatures = new TransformersTensor('float32', new Float32Array(1), [dims[0], 1, 1]);

  try {
    let resolvedLanguage = language;
    let detectedLanguage = undefined;

    if (resolvedLanguage === null) {
      const probeOutput = await model.generate({
        input_features: dummyInputFeatures,
        encoder_outputs: encoderOutputs,
        max_new_tokens: 1,
        return_dict_in_generate: true,
        output_scores: true,
        return_timestamps: false,
        is_multilingual: true,
        task: 'transcribe',
      });
      const langToId = model?.generation_config?.lang_to_id;
      const firstScores = probeOutput?.scores?.[0]?.data;
      const candidates = extractWhisperLanguageCandidates(firstScores, langToId);
      let topLanguage = candidates[0]?.language ?? null;
      if (!topLanguage) {
        const firstTokenId = extractFirstGeneratedTokenId(probeOutput);
        if (firstTokenId !== null && langToId && typeof langToId === 'object') {
          for (const [token, id] of Object.entries(langToId)) {
            if (Number(id) === firstTokenId) {
              topLanguage = parseWhisperLanguageToken(token);
              break;
            }
          }
        }
      }
      if (!topLanguage && typeof tokenizer?.decode === 'function') {
        topLanguage = getWhisperLanguageCode(probeOutput, (ids, opts) => tokenizer.decode(ids, opts));
      }
      if (topLanguage) {
        resolvedLanguage = topLanguage;
        detectedLanguage = topLanguage;
      }
    }

    const maxTokens = Math.max(
      16,
      Math.min(
        Number.isFinite(maxNewTokens) ? Math.floor(maxNewTokens) : 256,
        Number.isFinite(model?.config?.max_target_positions) ? model.config.max_target_positions - 8 : 256,
      ),
    );

    const safeNumBeams = Number.isInteger(numBeams) && numBeams > 1 ? numBeams : 1;
    const output = await model.generate({
      input_features: dummyInputFeatures,
      encoder_outputs: encoderOutputs,
      ...(resolvedLanguage ? { language: resolvedLanguage } : {}),
      task: 'transcribe',
      return_timestamps: false,
      num_beams: safeNumBeams,
      no_repeat_ngram_size: noRepeatNgramSize,
      max_new_tokens: maxTokens,
      ...(streamer ? { streamer } : {}),
    });

    const tokenIds = extractTokenSequence(output);
    const decodedRaw = tokenIds.length > 0
      ? tokenizer.decode(tokenIds, { skip_special_tokens: true })
      : '';
    const text = collapseRepetitionHallucinations(String(decodedRaw ?? '')).trim();
    return { text, language: detectedLanguage };
  } finally {
    if (typeof encoderOutputs.dispose === 'function') {
      try {
        encoderOutputs.dispose();
      } catch {
        // Ignore dispose errors.
      }
    }
    if (typeof dummyInputFeatures.dispose === 'function') {
      try {
        dummyInputFeatures.dispose();
      } catch {
        // Ignore dispose errors.
      }
    }
  }
}
