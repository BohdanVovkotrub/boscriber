import { isFatalWasmMemoryError } from './windowedAudio.js';

export const DEFAULT_SPLIT_MACRO_BATCH_MAX_SEGMENTS = 3;
export const DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS = 90;
export const DEFAULT_SPLIT_MAX_SINGLE_ARTIFACT_BYTES = 524_288_000; // 500 MiB

/**
 * Validates and resolves the explicit Split Mobile profile for a catalog model.
 * Returns null if the model has no verified splitMobileProfile or exceeds its safety cap.
 */
export function resolveSplitModelProfile(
  model,
  { platform = 'desktop', devicePreference = 'auto', webgpuAvailable = true } = {},
) {
  const profile = model?.splitMobileProfile;
  if (!profile || typeof profile !== 'object') return null;

  const platforms = Array.isArray(profile.platforms) ? profile.platforms : [];
  if (!platforms.includes(platform)) return null;

  const defaultEp = profile.executionProvider === 'webgpu' ? 'webgpu' : 'wasm';
  const encoderEp =
    profile.encoderExecutionProvider === 'webgpu' || profile.encoderExecutionProvider === 'wasm'
      ? profile.encoderExecutionProvider
      : defaultEp;
  const decoderEp =
    profile.decoderExecutionProvider === 'webgpu' || profile.decoderExecutionProvider === 'wasm'
      ? profile.decoderExecutionProvider
      : defaultEp;
  const usesWebGpu = encoderEp === 'webgpu' || decoderEp === 'webgpu';

  if (profile.requireExplicitWebGpuPreference && devicePreference !== 'webgpu') {
    return null;
  }
  if (usesWebGpu && (devicePreference === 'wasm' || webgpuAvailable === false)) {
    return null;
  }

  if (
    typeof profile.encoderArtifact !== 'string' ||
    !profile.encoderArtifact.endsWith('.onnx') ||
    typeof profile.decoderArtifact !== 'string' ||
    !profile.decoderArtifact.endsWith('.onnx')
  ) {
    return null;
  }

  const maxBytes =
    typeof profile.maxSingleArtifactBytes === 'number' && profile.maxSingleArtifactBytes > 0
      ? profile.maxSingleArtifactBytes
      : DEFAULT_SPLIT_MAX_SINGLE_ARTIFACT_BYTES;

  if (
    (typeof profile.encoderBytes === 'number' && profile.encoderBytes > maxBytes) ||
    (typeof profile.decoderBytes === 'number' && profile.decoderBytes > maxBytes)
  ) {
    return null;
  }

  if (
    !Number.isInteger(profile.numMelBins) ||
    profile.numMelBins <= 0 ||
    !Number.isInteger(profile.hiddenSize) ||
    profile.hiddenSize <= 0 ||
    !Number.isInteger(profile.maxSourcePositions) ||
    profile.maxSourcePositions <= 0
  ) {
    return null;
  }

  const maxBatchSegments =
    Number.isInteger(profile.maxBatchSegments) && profile.maxBatchSegments > 0
      ? profile.maxBatchSegments
      : undefined;

  return {
    executionProvider: defaultEp,
    encoderExecutionProvider: encoderEp,
    decoderExecutionProvider: decoderEp,
    ...(maxBatchSegments ? { maxBatchSegments } : {}),
    requireExplicitWebGpuPreference: Boolean(profile.requireExplicitWebGpuPreference),
    encoderArtifact: profile.encoderArtifact,
    encoderDtype: profile.encoderDtype,
    encoderBytes: profile.encoderBytes ?? null,
    decoderArtifact: profile.decoderArtifact,
    decoderDtype: profile.decoderDtype,
    decoderBytes: profile.decoderBytes ?? null,
    maxSingleArtifactBytes: maxBytes,
    numMelBins: profile.numMelBins,
    hiddenSize: profile.hiddenSize,
    maxSourcePositions: profile.maxSourcePositions,
  };
}

/**
 * Routes ONLY file transcription on supported mobile platforms for models that declare
 * a verified splitMobileProfile. Never enables Split Runner for Live or Tiny/Base/Small.
 */
export function shouldUseSplitWhisperRunner({
  model = null,
  platform = 'desktop',
  mode = 'file',
  devicePreference = 'auto',
  webgpuAvailable = true,
} = {}) {
  if (mode !== 'file') return false;
  if (platform !== 'ios' && platform !== 'android') return false;
  return resolveSplitModelProfile(model, { platform, devicePreference, webgpuAvailable }) !== null;
}

/** Returns true when a resolved Split profile runs at least one stage on WebGPU. */
export function isHybridGpuSplitProfile(profile) {
  if (!profile || typeof profile !== 'object') return false;
  const enc = profile.encoderExecutionProvider ?? profile.executionProvider;
  const dec = profile.decoderExecutionProvider ?? profile.executionProvider;
  return enc === 'webgpu' || dec === 'webgpu';
}

export const SPLIT_GPU_CPU_FALLBACK_HINT =
  'Рекомендуємо перемкнутися на режим CPU — він повільніший, але стабільніший на смартфоні.';

/** Appends the CPU fallback recommendation once to a user-facing error message. */
export function appendCpuFallbackRecommendation(message = '') {
  const base = String(message ?? '').trim();
  if (!base) return SPLIT_GPU_CPU_FALLBACK_HINT;
  if (base.includes('режим CPU')) return base;
  return `${base} ${SPLIT_GPU_CPU_FALLBACK_HINT}`;
}

export function resolveAdaptiveDecoderBatchLimits(totalAudioSeconds = 0) {
  const duration = Number(totalAudioSeconds);
  if (!Number.isFinite(duration) || duration <= 60) {
    // Short clips (<= 1 min): decode entire clip in 1 Decoder Worker launch.
    return { maxDecoderBatchSegments: 6, maxDecoderBatchAudioSeconds: 65 };
  }
  if (duration <= 180) {
    // Medium clips (1..3 min): surface first partial text fast (~12-15s) with only 2-3 Decoder launches.
    return { maxDecoderBatchSegments: 4, maxDecoderBatchAudioSeconds: 60 };
  }
  // Long recordings (> 3 min): pair with 90s streaming window so each window uses 1 Decoder Worker.
  return { maxDecoderBatchSegments: 6, maxDecoderBatchAudioSeconds: 90 };
}

/**
 * Returns the streaming decode window size for Split Whisper on long files.
 * Because VAD runs in a separate disposable worker before Split Encoder/Decoder start,
 * 90s windows (~5.7 MB PCM) cut VAD + Decoder launches by 3x on 40-min recordings.
 */
export function resolveSplitStreamingWindowSeconds(fileDurationSeconds = 0) {
  const duration = Number(fileDurationSeconds);
  if (Number.isFinite(duration) && duration > 180) {
    return 90;
  }
  return 60;
}

/**
 * Slices a sequence of variable-duration VAD segments into bounded macro-batches
 * respecting both segment count and total audio duration (never assuming every segment is 30s).
 */
export function planSplitMacroBatch(
  segments = [],
  {
    startIndex = 0,
    maxSegments = DEFAULT_SPLIT_MACRO_BATCH_MAX_SEGMENTS,
    maxAudioSeconds = DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS,
  } = {},
) {
  if (!Array.isArray(segments) || startIndex >= segments.length || startIndex < 0) {
    return { items: [], nextIndex: Array.isArray(segments) ? segments.length : 0, batchAudioSeconds: 0 };
  }

  const safeMaxSegments = Math.max(1, Math.floor(maxSegments));
  const safeMaxAudio = Math.max(1, Number(maxAudioSeconds) || DEFAULT_SPLIT_MACRO_BATCH_MAX_AUDIO_SECONDS);
  const items = [];
  let batchAudioSeconds = 0;
  let index = startIndex;

  while (index < segments.length && items.length < safeMaxSegments) {
    const seg = segments[index];
    const segDur =
      typeof seg?.end === 'number' && typeof seg?.start === 'number' && seg.end > seg.start
        ? seg.end - seg.start
        : 0;
    if (items.length > 0 && batchAudioSeconds + segDur > safeMaxAudio) {
      break;
    }
    items.push(seg);
    batchAudioSeconds += segDur;
    index += 1;
  }

  return { items, nextIndex: index, batchAudioSeconds };
}

/**
 * Computes strictly monotonic global progress (1..99) across split Encoder (0..45%)
 * and Decoder (45..100%) phases within the active macro-batch or audio window.
 */
export function calculateSplitProgress({
  completedAudioSeconds = 0,
  batchAudioSeconds = 0,
  totalAudioSeconds = 0,
  phase = 'encode',
  phaseFraction = 0,
  previousProgress = null,
} = {}) {
  const prev =
    typeof previousProgress === 'number' && Number.isFinite(previousProgress)
      ? Math.min(99, Math.max(1, previousProgress))
      : null;

  if (!Number.isFinite(totalAudioSeconds) || totalAudioSeconds <= 0) {
    return prev;
  }

  const clampedPhase = Math.min(1, Math.max(0, Number.isFinite(phaseFraction) ? phaseFraction : 0));
  const encodeWeight = 0.45;
  const batchProgress =
    phase === 'decode'
      ? encodeWeight + (1 - encodeWeight) * clampedPhase
      : encodeWeight * clampedPhase;

  const effectiveAudio = Math.min(
    totalAudioSeconds,
    Math.max(0, completedAudioSeconds) + Math.max(0, batchAudioSeconds) * batchProgress,
  );
  const rawPercent = (effectiveAudio / totalAudioSeconds) * 100;
  const monotonic = prev !== null ? Math.max(prev, rawPercent) : rawPercent;
  return Math.min(99, Math.max(1, monotonic));
}

const F32_VIEW = new Float32Array(1);
const U32_VIEW = new Uint32Array(F32_VIEW.buffer);

/**
 * IEEE 754 float32 -> float16 encoder (2x smaller disk footprint for encoder_hidden_states).
 * Clamps overflow to +-65504 (max finite fp16) to avoid accidental Inf propagation in Whisper attention.
 */
export function encodeFloat32ToFloat16(input) {
  if (!(input instanceof Float32Array)) {
    throw new TypeError('Expected Float32Array for float16 encoding.');
  }
  const out = new Uint16Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    F32_VIEW[0] = input[i];
    const bits = U32_VIEW[0];
    const sign = (bits >>> 16) & 0x8000;
    const exp = (bits >>> 23) & 0xff;
    const frac = bits & 0x007fffff;

    if (exp === 0xff) {
      // NaN -> canonical qNaN; Inf -> clamp to max finite fp16 (0x7bff)
      out[i] = frac !== 0 ? sign | 0x7e00 : sign | 0x7bff;
      continue;
    }

    const unbiased = exp - 127;
    if (unbiased > 15) {
      out[i] = sign | 0x7bff; // clamp finite overflow to 65504
      continue;
    }
    if (unbiased < -24) {
      out[i] = sign; // underflow to signed zero
      continue;
    }
    if (unbiased < -14) {
      // Subnormal fp16
      const mantissa = (0x00800000 | frac) >>> (-14 - unbiased + 13);
      out[i] = sign | mantissa;
      continue;
    }

    const hExp = (unbiased + 15) << 10;
    const hFrac = (frac + 0x00001000) >>> 13;
    if (hFrac >= 0x400) {
      const nextExp = hExp + 0x400;
      out[i] = nextExp >= 0x7c00 ? sign | 0x7bff : sign | nextExp;
    } else {
      out[i] = sign | hExp | hFrac;
    }
  }
  return out;
}

/** IEEE 754 float16 -> float32 decoder. */
export function decodeFloat16ToFloat32(input) {
  if (!(input instanceof Uint16Array)) {
    throw new TypeError('Expected Uint16Array for float16 decoding.');
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    const h = input[i];
    const sign = (h & 0x8000) << 16;
    const exp = (h >>> 10) & 0x1f;
    const frac = h & 0x03ff;

    if (exp === 0) {
      if (frac === 0) {
        U32_VIEW[0] = sign;
      } else {
        // Subnormal float16 -> normalized float32
        let f = frac;
        let e = -14;
        while ((f & 0x0400) === 0) {
          f <<= 1;
          e -= 1;
        }
        f &= 0x03ff;
        U32_VIEW[0] = sign | ((e + 127) << 23) | (f << 13);
      }
    } else if (exp === 31) {
      U32_VIEW[0] = sign | 0x7f800000 | (frac << 13);
    } else {
      U32_VIEW[0] = sign | ((exp - 15 + 127) << 23) | (frac << 13);
    }
    out[i] = F32_VIEW[0];
  }
  return out;
}

export function isWebGpuRuntimeError(error) {
  const message = error instanceof Error ? error.message : String(error ?? '');
  // `ERR: [webgpu] RangeError: Out of memory` is a WebKit/WASM linear-memory allocation failure
  // during initWasm(), not a Metal GPU runtime/watchdog error.
  if (isFatalWasmMemoryError(message)) {
    return false;
  }
  return /webgpu|mapasyncstatus|buffer_manager\.cc|device.*lost|gpu.*buffer/i.test(message);
}

/**
 * Classifies Split Runner failures into distinct operational buckets so we NEVER
 * blindly retry session-init OOMs by shrinking batch size (which cannot help)
 * and NEVER mask real storage/preprocessing/graph errors as OOM recovery.
 */
export function classifySplitError(error, { stage = 'inference' } = {}) {
  const name = error instanceof Error ? error.name : '';
  const message = error instanceof Error ? error.message : String(error ?? '');

  if (name === 'AbortError') {
    return { kind: 'abort', retryableWithSmallerBatch: false };
  }
  if (name === 'QuotaExceededError' || /quota|недостатньо місця/i.test(message)) {
    return { kind: 'storage-quota', retryableWithSmallerBatch: false };
  }
  if (isFatalWasmMemoryError(message) || /memory access out of bounds|std::bad_alloc/i.test(message)) {
    if (stage === 'session-init') {
      return { kind: 'session-init-oom', retryableWithSmallerBatch: false };
    }
    return { kind: 'inference-oom', retryableWithSmallerBatch: true };
  }
  return { kind: 'fatal', retryableWithSmallerBatch: false };
}
