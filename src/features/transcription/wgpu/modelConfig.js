/**
 * Declarative model configurations and runtime uncertainty controls for
 * Zero-ONNX Whisper WebGPU/WGSL Prototype (Stage 21).
 *
 * Scope: OpenAI Whisper Large-v3 Turbo (809M, primary target) and
 * OpenAI Whisper Small (244M, verification control), plus micro configs
 * for fast deterministic GPU/CPU correctness checks.
 */

export const STORAGE_ALIGNMENT_BYTES = 256;
export const Q4_0_GROUP_SIZE = 32;
export const Q8_0_GROUP_SIZE = 32;

/**
 * Default runtime feature flags isolating unverified hardware/numerical choices.
 * Every option can be switched via configuration without rewriting kernels.
 */
export const DEFAULT_RUNTIME_OPTIONS = Object.freeze({
  /** 'fp32' default for initial correctness; 'fp16' opt-in after E-FP16-MAX */
  hBufferPrecision: 'fp32',
  /** 'auto' picks 32x32 if maxComputeWorkgroupStorageSize >= 28672, else 16x32 register-O_i */
  attentionProfile: 'auto',
  /** '2B-Full' primary (1x dequant, 12.50 MiB scratch); '2B-LowMem' fallback (6.25 MiB) */
  ffnStrategy: '2B-Full',
  /** 'q4_0' primary for Encoder/Decoder 2D weights; 'fp16' control reference */
  weightQuant: 'q4_0',
  /** 'q4_0' or 'q8_0' for tied token_embedding / lm_head (W_E = W_lm) */
  embeddingQuant: 'q4_0',
  /** 'resident' (Small) or 'opfs-2slot' (Large-v3 Turbo k-2 double-buffered streaming) */
  streamingMode: 'auto',
  /** Initial Safari watchdog policy: 1 Encoder layer = 1 CommandBuffer submission */
  layersPerCommandBuffer: 1,
  /** Chunk size for OPFS -> queue.writeBuffer transfers (4 MiB) */
  uploadChunkBytes: 4 * 1024 * 1024,
  /** FFN sequence tiling size (T_tile=256 for 2B-Full; 750 for 2B-LowMem) */
  ffnSeqTileSize: 256,
  /** Lazy/phased WGSL compilation: compile Encoder pipelines first, Decoder on first use */
  lazyPipelineCompilation: true,
  /** Prefer shader-f16 when supported by GPUDevice */
  preferShaderF16: true,
});

/**
 * OpenAI Whisper Small (244M nominal / 241,734,912 exact params incl. pos embeddings).
 * Control model for numerical verification and shared kernel testing.
 */
export const WHISPER_SMALL_CONFIG = Object.freeze({
  id: 'whisper-small',
  displayName: 'OpenAI Whisper Small (244M)',
  role: 'control',
  dModel: 768,
  numHeads: 12,
  headDim: 64,
  dFfn: 3072,
  encoderLayers: 12,
  decoderLayers: 12,
  nMels: 80,
  nFft: 400,
  hopLength: 160,
  sampleRate: 16000,
  encoderInputFrames: 3000,
  encoderSeqLen: 1500,
  maxDecoderTokens: 448,
  vocabSize: 51865,
  vocabSizePadded: 51968, // 203 * 256 (exact 256-B alignment for Q4_0 SoA scales)
  numLanguages: 99,
  layerNormEps: 1e-5,
  defaultStreamingMode: 'resident',
  specialTokens: Object.freeze({
    eot: 50257,
    sot: 50258,
    langStart: 50259,
    langEndExclusive: 50358, // 99 languages: 50259..50357
    translate: 50358,
    transcribe: 50359,
    startOfLm: 50360,
    startOfPrev: 50361,
    noSpeech: 50362,
    noTimestamps: 50363,
    timestampBegin: 50364,
  }),
  beginSuppressTokens: Object.freeze([220, 50257]),
});

/**
 * OpenAI Whisper Large-v3 Turbo (809M nominal / 808,878,080 exact params incl. pos embeddings).
 * Primary target model for local iPhone 16e Safari Zero-ONNX execution.
 */
export const WHISPER_LARGE_V3_TURBO_CONFIG = Object.freeze({
  id: 'whisper-large-v3-turbo',
  displayName: 'OpenAI Whisper Large-v3 Turbo (809M)',
  role: 'primary-target',
  dModel: 1280,
  numHeads: 20,
  headDim: 64,
  dFfn: 5120,
  encoderLayers: 32,
  decoderLayers: 4,
  nMels: 128,
  nFft: 400,
  hopLength: 160,
  sampleRate: 16000,
  encoderInputFrames: 3000,
  encoderSeqLen: 1500,
  maxDecoderTokens: 448,
  vocabSize: 51866, // Includes <|yue|> at 50358
  vocabSizePadded: 51968, // 203 * 256
  numLanguages: 100,
  layerNormEps: 1e-5,
  defaultStreamingMode: 'opfs-2slot',
  specialTokens: Object.freeze({
    eot: 50257,
    sot: 50258,
    langStart: 50259,
    langEndExclusive: 50359, // 100 languages: 50259..50358 (<|yue|> = 50358)
    yue: 50358,
    translate: 50359,
    transcribe: 50360,
    startOfLm: 50361,
    startOfPrev: 50362,
    noSpeech: 50363,
    noTimestamps: 50364,
    timestampBegin: 50365,
  }),
  beginSuppressTokens: Object.freeze([220, 50257]),
});

/**
 * Creates a scaled-down micro configuration preserving exact Whisper architectural
 * invariants (headDim=64, k_proj bias=false, odd seqLen % 32 != 0 for OOB guard testing,
 * vocabSize < vocabSizePadded for idx < V guard testing) for fast CPU/GPU oracle tests.
 */
export function createMicroModelConfig(overrides = {}) {
  const base = {
    id: overrides.id ?? 'whisper-micro-test',
    displayName: overrides.displayName ?? 'Whisper Micro Test Config',
    role: 'test-micro',
    dModel: overrides.dModel ?? 128,
    numHeads: overrides.numHeads ?? 2,
    headDim: 64,
    dFfn: overrides.dFfn ?? 256,
    encoderLayers: overrides.encoderLayers ?? 2,
    decoderLayers: overrides.decoderLayers ?? 2,
    nMels: overrides.nMels ?? 32,
    nFft: 400,
    hopLength: 160,
    sampleRate: 16000,
    encoderInputFrames: overrides.encoderInputFrames ?? 76, // -> conv2 stride 2 => 38 (38 % 32 = 6 != 0!)
    encoderSeqLen: overrides.encoderSeqLen ?? 38,
    maxDecoderTokens: overrides.maxDecoderTokens ?? 16,
    vocabSize: overrides.vocabSize ?? 518, // Non-multiple of 256 to test idx < V guard!
    vocabSizePadded: overrides.vocabSizePadded ?? 576, // 9 * 64 (multiple of 64/32)
    numLanguages: overrides.numLanguages ?? 6,
    layerNormEps: 1e-5,
    defaultStreamingMode: overrides.defaultStreamingMode ?? 'resident',
    specialTokens: Object.freeze({
      eot: 499,
      sot: 500,
      langStart: 501,
      langEndExclusive: 507, // 6 languages: 501..506
      translate: 507,
      transcribe: 508,
      startOfLm: 509,
      startOfPrev: 510,
      noSpeech: 511,
      noTimestamps: 512,
      timestampBegin: 513,
      ...(overrides.specialTokens ?? {}),
    }),
    beginSuppressTokens: Object.freeze(overrides.beginSuppressTokens ?? [10, 499]),
  };

  if (base.dModel !== base.numHeads * base.headDim) {
    throw new Error(`Invalid micro config: dModel (${base.dModel}) != numHeads * headDim`);
  }
  if (base.dModel % Q4_0_GROUP_SIZE !== 0 || base.dFfn % Q4_0_GROUP_SIZE !== 0) {
    throw new Error('dModel and dFfn must be multiples of Q4_0_GROUP_SIZE (32)');
  }
  return Object.freeze(base);
}

export const MODEL_CONFIGS = Object.freeze({
  'whisper-small': WHISPER_SMALL_CONFIG,
  'whisper-large-v3-turbo': WHISPER_LARGE_V3_TURBO_CONFIG,
});

export function getModelConfig(modelId) {
  const cfg = MODEL_CONFIGS[modelId];
  if (!cfg) {
    throw new Error(`Unsupported Whisper prototype modelId: "${modelId}". Supported: ${Object.keys(MODEL_CONFIGS).join(', ')}`);
  }
  return cfg;
}

export function resolveRuntimeOptions(modelConfig, userOptions = {}) {
  const merged = { ...DEFAULT_RUNTIME_OPTIONS, ...userOptions };
  if (merged.streamingMode === 'auto') {
    merged.streamingMode = modelConfig.defaultStreamingMode;
  }
  if (merged.ffnStrategy === '2B-LowMem' && userOptions.ffnSeqTileSize == null) {
    merged.ffnSeqTileSize = Math.min(750, modelConfig.encoderSeqLen);
  }
  return Object.freeze(merged);
}

/**
 * Computes exact parameter counts (verified in Gate 0 G0-A) for any Whisper model config.
 */
export function computeExactParameterCounts(cfg) {
  const d = cfg.dModel;
  const dFfn = cfg.dFfn;
  const conv1Weights = d * cfg.nMels * 3;
  const conv1Bias = d;
  const conv2Weights = d * d * 3;
  const conv2Bias = d;
  const encPos = cfg.encoderSeqLen * d;
  // 1 Encoder layer: q,k,v,out (4*d^2) + fc1,fc2 (2*d*d_ffn) 2D;
  // 1D: ln1(2d) + ln2(2d) + q/v/out/fc2 bias (4d) + fc1 bias (d_ffn); k_proj has bias=False
  const encLayer2D = 4 * d * d + 2 * d * dFfn;
  const encLayer1D = 8 * d + dFfn;
  const encLnPost = 2 * d;

  const encoderTotal =
    conv1Weights + conv1Bias + conv2Weights + conv2Bias + encPos +
    cfg.encoderLayers * (encLayer2D + encLayer1D) + encLnPost;

  // 1 Decoder layer: self q,k,v,out (4*d^2) + cross q,k,v,out (4*d^2) + fc1,fc2 (2*d*d_ffn)
  // 1D: 3*LN(6d) + self q,v,out bias (3d) + cross q,v,out bias (3d) + fc2 bias (d) + fc1 bias (d_ffn)
  const decLayer2D = 8 * d * d + 2 * d * dFfn;
  const decLayer1D = 13 * d + dFfn;
  const decPos = cfg.maxDecoderTokens * d;
  const decLn = 2 * d;
  const tokenEmbed = cfg.vocabSize * d; // Weight-tied with lm_head (counted once)

  const decoderTotal =
    tokenEmbed + decPos + cfg.decoderLayers * (decLayer2D + decLayer1D) + decLn;

  return {
    encLayer2D,
    encLayer1D,
    decLayer2D,
    decLayer1D,
    encoderTotal,
    decoderTotal,
    totalWithPos: encoderTotal + decoderTotal,
    totalWithoutEncPos: encoderTotal - encPos + decoderTotal,
  };
}
