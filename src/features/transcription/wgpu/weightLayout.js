/**
 * Binary weight layout specification, IEEE-754 FP16 conversion, and
 * SoA Q4_0 / Q8_0 quantization & packing for WGSL compute kernels.
 *
 * WGSL lacks scalar u16, so AoS 18-byte Q4_0 blocks break 4-byte / 16-byte
 * alignment. This module enforces Structure-of-Arrays (SoA) layout with strict
 * 256-byte offset alignment (minStorageBufferOffsetAlignment = 256):
 *   - qs:     array<vec4<u32>> (16 B per 32-element group; 8 x 4-bit nibbles/u32)
 *   - scales: array<f16>       (2 B per 32-element group; packed as Uint16Array)
 */

import { Q4_0_GROUP_SIZE, Q8_0_GROUP_SIZE, STORAGE_ALIGNMENT_BYTES } from './modelConfig.js';

export const WGPU_BIN_MAGIC = 0x55504757; // 'WGPU' LE
export const WGPU_BIN_VERSION = 1;

export function alignUp(value, alignment = STORAGE_ALIGNMENT_BYTES) {
  return Math.ceil(value / alignment) * alignment;
}

const _f32Buf = new ArrayBuffer(4);
const _f32View = new Float32Array(_f32Buf);
const _u32View = new Uint32Array(_f32Buf);

/**
 * Converts a JS number (FP32) to IEEE-754 binary16 (uint16 bit pattern)
 * with round-to-nearest-even and finite clamping (no NaN generation on normal floats).
 */
export function float32ToFloat16Bits(val) {
  if (Number.isNaN(val)) return 0x7e00;
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;

  if (((x >>> 23) & 0xff) === 0xff) {
    return sign | 0x7c00 | (mant ? 0x0200 : 0);
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    if ((mant & 0x00001000) !== 0) {
      mant += 0x00002000;
    }
    return sign | (mant >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7bff; // Clamp overflow to max finite FP16 (65504) for weights/scales
  }
  // Round to nearest even
  const roundBit = 0x00001000;
  if ((mant & roundBit) !== 0 && ((mant & 0x00000fff) !== 0 || (mant & 0x00002000) !== 0)) {
    mant += roundBit;
    if ((mant & 0x00800000) !== 0) {
      mant = 0;
      exp += 1;
      if (exp >= 31) return sign | 0x7bff;
    }
  }
  return sign | (exp << 10) | (mant >>> 13);
}

/**
 * Converts IEEE-754 binary16 bit pattern (uint16) to JS number (FP32 exact).
 */
export function float16BitsToFloat32(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >>> 10) & 0x1f;
  const mant = h & 0x03ff;

  if (exp === 0) {
    if (mant === 0) {
      _u32View[0] = sign;
      return _f32View[0];
    }
    // Subnormal
    let e = -14;
    let m = mant;
    while ((m & 0x0400) === 0) {
      m <<= 1;
      e -= 1;
    }
    m &= 0x03ff;
    _u32View[0] = sign | ((e + 127) << 23) | (m << 13);
    return _f32View[0];
  }
  if (exp === 31) {
    _u32View[0] = sign | 0x7f800000 | (mant << 13);
    return _f32View[0];
  }
  _u32View[0] = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  return _f32View[0];
}

export function packFloat32ToFloat16Array(src) {
  const out = new Uint16Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = float32ToFloat16Bits(src[i]);
  }
  return out;
}

export function unpackFloat16ArrayToFloat32(src) {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    out[i] = float16BitsToFloat32(src[i]);
  }
  return out;
}

/**
 * Quantizes a Float32Array [rows, cols] (cols % 32 === 0) into SoA Q4_0:
 *   - qs:     Uint32Array (4 x u32 = 16 B per group of 32 weights)
 *   - scales: Uint16Array (1 x f16 = 2 B per group of 32 weights)
 * Formula: w_hat = f16(scale) * (q - 8), where q in [0..15].
 */
export function quantizeQ4_0SoA(weights, rows, cols) {
  if (cols % Q4_0_GROUP_SIZE !== 0) {
    throw new Error(`Q4_0 requires cols (${cols}) to be a multiple of ${Q4_0_GROUP_SIZE}`);
  }
  if (weights.length !== rows * cols) {
    throw new Error(`Expected ${rows * cols} weights, got ${weights.length}`);
  }
  const numGroups = (rows * cols) / Q4_0_GROUP_SIZE;
  const qs = new Uint32Array(numGroups * 4);
  const scales = new Uint16Array(numGroups);

  for (let g = 0; g < numGroups; g++) {
    const base = g * Q4_0_GROUP_SIZE;
    let maxAbs = 0;
    for (let i = 0; i < Q4_0_GROUP_SIZE; i++) {
      const a = Math.abs(weights[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scaleF32 = maxAbs === 0 ? 0 : maxAbs / 7.0;
    const scaleBits = float32ToFloat16Bits(scaleF32);
    scales[g] = scaleBits;
    const effScale = float16BitsToFloat32(scaleBits);
    const invScale = effScale === 0 ? 0 : 1.0 / effScale;

    for (let word = 0; word < 4; word++) {
      let packed = 0;
      for (let nibble = 0; nibble < 8; nibble++) {
        const val = weights[base + word * 8 + nibble];
        let q = Math.round(val * invScale) + 8;
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        packed |= (q & 0xf) << (nibble * 4);
      }
      qs[g * 4 + word] = packed >>> 0;
    }
  }

  return {
    rows,
    cols,
    numGroups,
    qs,
    scales,
    qsBytes: qs.byteLength,
    scalesBytes: scales.byteLength,
  };
}

/**
 * Reference CPU dequantizer for SoA Q4_0 (matches dequant_q4_to_f16 WGSL kernel).
 */
export function dequantizeQ4_0SoA(qs, scales, rows, cols, roundToF16 = true) {
  const numGroups = (rows * cols) / Q4_0_GROUP_SIZE;
  const out = new Float32Array(rows * cols);
  for (let g = 0; g < numGroups; g++) {
    const s = float16BitsToFloat32(scales[g]);
    const base = g * Q4_0_GROUP_SIZE;
    for (let word = 0; word < 4; word++) {
      const packed = qs[g * 4 + word];
      for (let nibble = 0; nibble < 8; nibble++) {
        const q = (packed >>> (nibble * 4)) & 0xf;
        const v = s * (q - 8);
        out[base + word * 8 + nibble] = roundToF16
          ? float16BitsToFloat32(float32ToFloat16Bits(v))
          : v;
      }
    }
  }
  return out;
}

/**
 * Quantizes a Float32Array [rows, cols] (cols % 32 === 0) into SoA Q8_0:
 *   - qs:     Uint32Array (8 x u32 = 32 B per group of 32 signed int8 weights)
 *   - scales: Uint16Array (1 x f16 = 2 B per group of 32 weights)
 * Used as configurable high-accuracy option for tied W_E = W_lm.
 */
export function quantizeQ8_0SoA(weights, rows, cols) {
  if (cols % Q8_0_GROUP_SIZE !== 0) {
    throw new Error(`Q8_0 requires cols (${cols}) to be a multiple of ${Q8_0_GROUP_SIZE}`);
  }
  const numGroups = (rows * cols) / Q8_0_GROUP_SIZE;
  const qsBytes = new Int8Array(rows * cols);
  const scales = new Uint16Array(numGroups);

  for (let g = 0; g < numGroups; g++) {
    const base = g * Q8_0_GROUP_SIZE;
    let maxAbs = 0;
    for (let i = 0; i < Q8_0_GROUP_SIZE; i++) {
      const a = Math.abs(weights[base + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scaleF32 = maxAbs === 0 ? 0 : maxAbs / 127.0;
    const scaleBits = float32ToFloat16Bits(scaleF32);
    scales[g] = scaleBits;
    const effScale = float16BitsToFloat32(scaleBits);
    const invScale = effScale === 0 ? 0 : 1.0 / effScale;

    for (let i = 0; i < Q8_0_GROUP_SIZE; i++) {
      let q = Math.round(weights[base + i] * invScale);
      if (q < -127) q = -127;
      if (q > 127) q = 127;
      qsBytes[base + i] = q;
    }
  }

  return {
    rows,
    cols,
    numGroups,
    qs: new Uint32Array(qsBytes.buffer, qsBytes.byteOffset, qsBytes.byteLength / 4),
    scales,
    qsBytes: qsBytes.byteLength,
    scalesBytes: scales.byteLength,
  };
}

export function dequantizeQ8_0SoA(qs, scales, rows, cols) {
  const numGroups = (rows * cols) / Q8_0_GROUP_SIZE;
  const qsBytes = new Int8Array(qs.buffer, qs.byteOffset, qs.byteLength);
  const out = new Float32Array(rows * cols);
  for (let g = 0; g < numGroups; g++) {
    const s = float16BitsToFloat32(scales[g]);
    const base = g * Q8_0_GROUP_SIZE;
    for (let i = 0; i < Q8_0_GROUP_SIZE; i++) {
      out[base + i] = s * qsBytes[base + i];
    }
  }
  return out;
}

/**
 * Computes exact 256-byte aligned sub-tensor offsets inside a single Encoder layer GPUBuffer.
 * Notice: for Whisper Small (d=768) and Large-v3 Turbo (d=1280), every single tensor
 * in Q4_0 SoA and FP16 has 0 bytes of alignment padding waste.
 */
export function computeEncoderLayerLayout(cfg, weightQuant = 'q4_0') {
  const d = cfg.dModel;
  const dFfn = cfg.dFfn;
  let cursor = 0;
  let paddingBytes = 0;
  const tensors = {};

  function alloc(name, byteLength, shape, dtype) {
    const aligned = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
    paddingBytes += aligned - cursor;
    tensors[name] = { offset: aligned, byteLength, shape, dtype };
    cursor = aligned + byteLength;
  }

  function alloc2D(name, rows, cols) {
    if (weightQuant === 'q4_0') {
      const groups = (rows * cols) / Q4_0_GROUP_SIZE;
      alloc(`${name}.qs`, groups * 16, [rows, cols], 'q4_0_qs');
      alloc(`${name}.scales`, groups * 2, [rows, cols / Q4_0_GROUP_SIZE], 'f16');
    } else if (weightQuant === 'q8_0') {
      const groups = (rows * cols) / Q8_0_GROUP_SIZE;
      alloc(`${name}.qs`, groups * 32, [rows, cols], 'q8_0_qs');
      alloc(`${name}.scales`, groups * 2, [rows, cols / Q8_0_GROUP_SIZE], 'f16');
    } else if (weightQuant === 'fp16') {
      alloc(`${name}.weight`, rows * cols * 2, [rows, cols], 'f16');
    } else {
      throw new Error(`Unsupported Encoder weightQuant: ${weightQuant}`);
    }
  }

  function alloc1D(name, length) {
    alloc(name, length * 2, [length], 'f16');
  }

  // Attention projections (k_proj has bias=False!)
  alloc2D('self_attn.q_proj', d, d);
  alloc2D('self_attn.k_proj', d, d);
  alloc2D('self_attn.v_proj', d, d);
  alloc2D('self_attn.out_proj', d, d);

  // FFN projections
  alloc2D('fc1', dFfn, d);
  alloc2D('fc2', d, dFfn);

  // 1D parameters (always FP16)
  alloc1D('self_attn_layer_norm.weight', d);
  alloc1D('self_attn_layer_norm.bias', d);
  alloc1D('self_attn.q_proj.bias', d);
  alloc1D('self_attn.v_proj.bias', d);
  alloc1D('self_attn.out_proj.bias', d);
  alloc1D('final_layer_norm.weight', d);
  alloc1D('final_layer_norm.bias', d);
  alloc1D('fc1.bias', dFfn);
  alloc1D('fc2.bias', d);

  const totalBytes = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
  paddingBytes += totalBytes - cursor;

  return {
    weightQuant,
    totalBytes,
    paddingBytes,
    tensors,
  };
}

/**
 * Computes exact 256-byte aligned sub-tensor offsets inside a single Decoder layer GPUBuffer.
 */
export function computeDecoderLayerLayout(cfg, weightQuant = 'q4_0') {
  const d = cfg.dModel;
  const dFfn = cfg.dFfn;
  let cursor = 0;
  let paddingBytes = 0;
  const tensors = {};

  function alloc(name, byteLength, shape, dtype) {
    const aligned = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
    paddingBytes += aligned - cursor;
    tensors[name] = { offset: aligned, byteLength, shape, dtype };
    cursor = aligned + byteLength;
  }

  function alloc2D(name, rows, cols) {
    if (weightQuant === 'q4_0') {
      const groups = (rows * cols) / Q4_0_GROUP_SIZE;
      alloc(`${name}.qs`, groups * 16, [rows, cols], 'q4_0_qs');
      alloc(`${name}.scales`, groups * 2, [rows, cols / Q4_0_GROUP_SIZE], 'f16');
    } else if (weightQuant === 'q8_0') {
      const groups = (rows * cols) / Q8_0_GROUP_SIZE;
      alloc(`${name}.qs`, groups * 32, [rows, cols], 'q8_0_qs');
      alloc(`${name}.scales`, groups * 2, [rows, cols / Q8_0_GROUP_SIZE], 'f16');
    } else if (weightQuant === 'fp16') {
      alloc(`${name}.weight`, rows * cols * 2, [rows, cols], 'f16');
    } else {
      throw new Error(`Unsupported Decoder weightQuant: ${weightQuant}`);
    }
  }

  function alloc1D(name, length) {
    alloc(name, length * 2, [length], 'f16');
  }

  // Self-attention (k_proj bias=False)
  alloc2D('self_attn.q_proj', d, d);
  alloc2D('self_attn.k_proj', d, d);
  alloc2D('self_attn.v_proj', d, d);
  alloc2D('self_attn.out_proj', d, d);

  // Cross-attention (k_proj bias=False)
  alloc2D('encoder_attn.q_proj', d, d);
  alloc2D('encoder_attn.k_proj', d, d);
  alloc2D('encoder_attn.v_proj', d, d);
  alloc2D('encoder_attn.out_proj', d, d);

  // FFN
  alloc2D('fc1', dFfn, d);
  alloc2D('fc2', d, dFfn);

  // 1D tensors (FP16)
  alloc1D('self_attn_layer_norm.weight', d);
  alloc1D('self_attn_layer_norm.bias', d);
  alloc1D('self_attn.q_proj.bias', d);
  alloc1D('self_attn.v_proj.bias', d);
  alloc1D('self_attn.out_proj.bias', d);
  alloc1D('encoder_attn_layer_norm.weight', d);
  alloc1D('encoder_attn_layer_norm.bias', d);
  alloc1D('encoder_attn.q_proj.bias', d);
  alloc1D('encoder_attn.v_proj.bias', d);
  alloc1D('encoder_attn.out_proj.bias', d);
  alloc1D('final_layer_norm.weight', d);
  alloc1D('final_layer_norm.bias', d);
  alloc1D('fc1.bias', dFfn);
  alloc1D('fc2.bias', d);

  const totalBytes = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
  paddingBytes += totalBytes - cursor;

  return {
    weightQuant,
    totalBytes,
    paddingBytes,
    tensors,
  };
}

/**
 * Computes exact layout for tied embedding / lm_head W_E [vocabSizePadded, dModel].
 */
export function computeEmbeddingLayout(cfg, embeddingQuant = 'q4_0') {
  const rows = cfg.vocabSizePadded;
  const cols = cfg.dModel;
  let cursor = 0;
  const tensors = {};

  function alloc(name, byteLength, shape, dtype) {
    const aligned = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
    tensors[name] = { offset: aligned, byteLength, shape, dtype };
    cursor = aligned + byteLength;
  }

  if (embeddingQuant === 'q4_0') {
    const groups = (rows * cols) / Q4_0_GROUP_SIZE;
    alloc('embed_tokens.qs', groups * 16, [rows, cols], 'q4_0_qs');
    alloc('embed_tokens.scales', groups * 2, [rows, cols / Q4_0_GROUP_SIZE], 'f16');
  } else if (embeddingQuant === 'q8_0') {
    const groups = (rows * cols) / Q8_0_GROUP_SIZE;
    alloc('embed_tokens.qs', groups * 32, [rows, cols], 'q8_0_qs');
    alloc('embed_tokens.scales', groups * 2, [rows, cols / Q8_0_GROUP_SIZE], 'f16');
  } else if (embeddingQuant === 'fp16') {
    alloc('embed_tokens.weight', rows * cols * 2, [rows, cols], 'f16');
  } else {
    throw new Error(`Unsupported embeddingQuant: ${embeddingQuant}`);
  }

  const totalBytes = alignUp(cursor, STORAGE_ALIGNMENT_BYTES);
  return { embeddingQuant, totalBytes, tensors };
}

/**
 * Packs a dictionary of Float32Array layer tensors into a single 256-B aligned Uint8Array
 * ready for OPFS storage or direct GPU upload.
 */
export function packLayerWeightsToBinary(layout, floatWeightsMap) {
  const buf = new ArrayBuffer(layout.totalBytes);
  const bytes = new Uint8Array(buf);

  const seen2D = new Set();
  for (const [name, spec] of Object.entries(layout.tensors)) {
    if (spec.dtype === 'q4_0_qs') {
      const baseName = name.slice(0, -3);
      seen2D.add(baseName);
      const src = floatWeightsMap[baseName];
      if (!src) throw new Error(`Missing 2D tensor "${baseName}" for Q4_0 packing`);
      const q = quantizeQ4_0SoA(src, spec.shape[0], spec.shape[1]);
      bytes.set(new Uint8Array(q.qs.buffer, q.qs.byteOffset, q.qs.byteLength), spec.offset);
      const scaleSpec = layout.tensors[`${baseName}.scales`];
      bytes.set(new Uint8Array(q.scales.buffer, q.scales.byteOffset, q.scales.byteLength), scaleSpec.offset);
    } else if (spec.dtype === 'q8_0_qs') {
      const baseName = name.slice(0, -3);
      seen2D.add(baseName);
      const src = floatWeightsMap[baseName];
      if (!src) throw new Error(`Missing 2D tensor "${baseName}" for Q8_0 packing`);
      const q = quantizeQ8_0SoA(src, spec.shape[0], spec.shape[1]);
      bytes.set(new Uint8Array(q.qs.buffer, q.qs.byteOffset, q.qs.byteLength), spec.offset);
      const scaleSpec = layout.tensors[`${baseName}.scales`];
      bytes.set(new Uint8Array(q.scales.buffer, q.scales.byteOffset, q.scales.byteLength), scaleSpec.offset);
    } else if (spec.dtype === 'f16') {
      if (name.endsWith('.scales') && seen2D.has(name.slice(0, -7))) continue;
      const srcName = name.endsWith('.weight') && !floatWeightsMap[name] ? name.slice(0, -7) : name;
      const src = floatWeightsMap[srcName];
      if (!src) throw new Error(`Missing FP16 tensor "${srcName}"`);
      const packed = packFloat32ToFloat16Array(src);
      bytes.set(new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength), spec.offset);
    }
  }

  return bytes;
}

/**
 * Computes exact total byte footprints for Encoder and Decoder (matching Gate 0 G0-A/G0-D).
 */
export function summarizeModelBinarySizes(cfg, weightQuant = 'q4_0', embeddingQuant = 'q4_0') {
  const encLayer = computeEncoderLayerLayout(cfg, weightQuant);
  const decLayer = computeDecoderLayerLayout(cfg, weightQuant);
  const emb = computeEmbeddingLayout(cfg, embeddingQuant);

  // FP16 stem (conv1 + conv2 + biases) + enc_pos + ln_post
  const conv1Bytes = (cfg.dModel * cfg.nMels * 3 + cfg.dModel) * 2;
  const conv2Bytes = (cfg.dModel * cfg.dModel * 3 + cfg.dModel) * 2;
  const stemBytes = conv1Bytes + conv2Bytes;
  const encPosBytes = cfg.encoderSeqLen * cfg.dModel * 2;
  const encLnPostBytes = 2 * cfg.dModel * 2;
  const encoderTotalBytes = stemBytes + encPosBytes + encLnPostBytes + cfg.encoderLayers * encLayer.totalBytes;

  const decPosBytes = cfg.maxDecoderTokens * cfg.dModel * 2;
  const decLnBytes = 2 * cfg.dModel * 2;
  const decoderNonEmbedBytes = decPosBytes + decLnBytes + cfg.decoderLayers * decLayer.totalBytes;
  const decoderTotalBytes = decoderNonEmbedBytes + emb.totalBytes;

  return {
    encLayerBytes: encLayer.totalBytes,
    encLayerPaddingBytes: encLayer.paddingBytes,
    enc2SlotsBytes: encLayer.totalBytes * 2,
    stemBytes,
    encPosBytes,
    encLnPostBytes,
    encoderTotalBytes,
    decLayerBytes: decLayer.totalBytes,
    decLayerPaddingBytes: decLayer.paddingBytes,
    decoderNonEmbedBytes,
    embeddingBytes: emb.totalBytes,
    decoderTotalBytes,
    grandTotalBytes: encoderTotalBytes + decoderTotalBytes,
  };
}
