/**
 * Core WGSL Compute Kernels for Zero-ONNX Whisper WebGPU Prototype (Stage 21.2).
 *
 * Strict architectural invariants enforced across every shader:
 * 1. <= 5 storage bindings + 1 uniform binding (Errata C3 compliant).
 * 2. Mandatory FP32 accumulation in GEMM, GEMV, LayerNorm, GELU, FlashAttention-2, STFT.
 *    NEVER uses dot(vec4<f16>, vec4<f16>) which returns f16.
 * 3. SoA Q4_0 layout (qs: array<vec4<u32>>, scales: array<f16> / packed u32) — zero u16 usage.
 * 4. FlashAttention-2 supports BOTH 32x32 (24.25 KiB) and 16x32 register-O_i (12.25 KiB < 16 KiB),
 *    with double OOB/all-masked guard: select(-1e30f, score, valid) + if (m_block > -1e29f).
 * 5. Configurable H_A/H_B precision ('fp32' default, 'fp16' opt-in); ZERO clamp(H_k).
 * 6. All workgroupBarrier() calls strictly in uniform control flow.
 * 7. Dynamic loop bounds read from var<uniform> (prevents compiler unroll storms).
 */

function f16Preamble(useF16) {
  return useF16 ? 'enable f16;\n' : '';
}

function actType(useF16) {
  return useF16 ? 'f16' : 'f32';
}

function hType(hPrecision, useF16) {
  return hPrecision === 'fp16' && useF16 ? 'f16' : 'f32';
}

/**
 * Helper snippet to read f16 scale from either array<f16> (when useF16) or packed array<u32> (when !useF16).
 */
function scaleBindingDecl(bindingIdx, useF16) {
  if (useF16) {
    return `@group(0) @binding(${bindingIdx}) var<storage, read> scales: array<f16>;`;
  }
  return `@group(0) @binding(${bindingIdx}) var<storage, read> scales_packed: array<u32>;`;
}

function readScaleExpr(groupIdxExpr, useF16) {
  if (useF16) {
    return `f32(scales[${groupIdxExpr}])`;
  }
  return `unpack2x16float(scales_packed[(${groupIdxExpr}) >> 1u])[(${groupIdxExpr}) & 1u]`;
}

/**
 * 1. Q4_0 SoA Dequantization: qs (vec4<u32>) + scales (f16) -> dense weight buffer (f16 or f32).
 * Storage bindings: 3 (qs, scales, out) + 1 uniform = 4 total.
 */
export function buildQ4DequantShader({ useF16 = true } = {}) {
  const outT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  numGroups: u32,
  qsGroupOffset: u32,
  scaleGroupOffset: u32,
  outElemOffset: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
${scaleBindingDecl(2, useF16)}
@group(0) @binding(3) var<storage, read_write> outWeights: array<${outT}>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.numGroups) {
    return;
  }
  let packed = qs[params.qsGroupOffset + g];
  let s = ${readScaleExpr('params.scaleGroupOffset + g', useF16)};
  let baseOut = params.outElemOffset + g * 32u;

  for (var w: u32 = 0u; w < 4u; w = w + 1u) {
    let word = packed[w];
    let subOut = baseOut + w * 8u;
    for (var n: u32 = 0u; n < 8u; n = n + 1u) {
      let q = (word >> (n * 4u)) & 0xfu;
      let val = s * (f32(q) - 8.0);
      outWeights[subOut + n] = ${outT}(val);
    }
  }
}
`;
}

/**
 * 1b. Q8_0 SoA Dequantization: qs (8 x u32 = 32 signed int8 per group) + scales (f16) -> dense weight buffer (f16 or f32).
 *     Nearly lossless vs FP16 (~-48 dB SQNR, 256x lower MSE than Q4_0), only +18.75 MiB VRAM for 2 Encoder slots!
 * Storage bindings: 3 (qs, scales, out) + 1 uniform = 4 total.
 */
export function buildQ8DequantShader({ useF16 = true } = {}) {
  const outT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  numGroups: u32,
  qsGroupOffset: u32,
  scaleGroupOffset: u32,
  outElemOffset: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
${scaleBindingDecl(2, useF16)}
@group(0) @binding(3) var<storage, read_write> outWeights: array<${outT}>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  if (g >= params.numGroups) {
    return;
  }
  let wordBase = (params.qsGroupOffset + g) * 8u;
  let s = ${readScaleExpr('params.scaleGroupOffset + g', useF16)};
  let baseOut = params.outElemOffset + g * 32u;

  for (var w: u32 = 0u; w < 8u; w = w + 1u) {
    let wordI32 = bitcast<i32>(qs[wordBase + w]);
    let subOut = baseOut + w * 4u;
    outWeights[subOut]      = ${outT}(s * f32(extractBits(wordI32, 0u, 8u)));
    outWeights[subOut + 1u] = ${outT}(s * f32(extractBits(wordI32, 8u, 8u)));
    outWeights[subOut + 2u] = ${outT}(s * f32(extractBits(wordI32, 16u, 8u)));
    outWeights[subOut + 3u] = ${outT}(s * f32(extractBits(wordI32, 24u, 8u)));
  }
}
`;
}

/**
 * 2. Register-Tiled 64x64x32 GEMM with STRICT FP32 accumulation (4x4 outputs/thread):
 *    Y[M, N] = X[M, K] * W[N, K]^T + (optional) bias[N]
 *    - Workgroup size: 16x16 = 256 threads; each thread computes 4x4 outputs via 4 x vec4<f32> fma.
 *    - Shared memory (transposed [32, 64] for bank-conflict-free contiguous vec4 reads):
 *        sX (2048 elems) + sW (2048 elems) = 8 KiB in f16 (16 KiB in f32) -> fits 16 KiB & 32 KiB!
 *    - 4x higher shared-memory arithmetic intensity and 16x fewer workgroups than naive 16x16 GEMM.
 *    - Full bounds guards for arbitrary M (e.g. T=1500, 1500 % 64 = 28) and dynamic K from uniform.
 * Storage bindings: 4 (X, W, Bias, Y) + 1 uniform = 5 total.
 */
export function buildGemmShader({ useF16 = true, inPrecision = 'act', outPrecision = 'act' } = {}) {
  const xT = inPrecision === 'fp32' ? 'f32' : actType(useF16);
  const wT = actType(useF16);
  const outT = outPrecision === 'fp32' ? 'f32' : actType(useF16);
  const sharedT = useF16 ? 'f16' : 'f32';
  return `${f16Preamble(useF16)}
struct Params {
  M: u32,
  N: u32,
  K: u32,
  hasBias: u32,
  applyGelu: u32,
  xOffset: u32,
  wOffset: u32,
  yOffset: u32,
  biasOffset: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${xT}>;
@group(0) @binding(2) var<storage, read> W: array<${wT}>;
@group(0) @binding(3) var<storage, read> Bias: array<${wT}>;
@group(0) @binding(4) var<storage, read_write> Y: array<${outT}>;

const TILE_M: u32 = 64u;
const TILE_N: u32 = 64u;
const TILE_K: u32 = 32u;

// Transposed [TILE_K=32, 64] tiles: 8 KiB total in f16 (16 KiB in f32)
var<workgroup> sX: array<${sharedT}, 2048>;
var<workgroup> sW: array<${sharedT}, 2048>;

fn gelu_f32(x: f32) -> f32 {
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(16, 16, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.y * 16u + lid.x; // 0..255
  let rBase = lid.y * 4u;        // 0, 4, ..., 60
  let cBase = lid.x * 4u;        // 0, 4, ..., 60
  let outRowBase = wg.y * TILE_M + rBase;
  let outColBase = wg.x * TILE_N + cBase;

  // Coalesced load coordinates: 64 rows x 4 threads/row x 8 contiguous K elements = 2048 elements
  let loadRow = tid >> 2u;         // 0..63
  let loadKBase = (tid & 3u) * 8u; // 0, 8, 16, 24
  let gRowX = wg.y * TILE_M + loadRow;
  let gRowW = wg.x * TILE_N + loadRow;
  let validRowX = gRowX < params.M;
  let validRowW = gRowW < params.N;
  let xRowOff = params.xOffset + gRowX * params.K;
  let wRowOff = params.wOffset + gRowW * params.K;

  var acc0 = vec4<f32>(0.0);
  var acc1 = vec4<f32>(0.0);
  var acc2 = vec4<f32>(0.0);
  var acc3 = vec4<f32>(0.0);

  let numTiles = (params.K + TILE_K - 1u) / TILE_K;

  for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
    let kBase = t * TILE_K + loadKBase;

    // Cooperative coalesced load into transposed shared tiles [k, row]
    for (var u: u32 = 0u; u < 8u; u = u + 1u) {
      let gK = kBase + u;
      let sharedIdx = (loadKBase + u) * 64u + loadRow;
      var xv: ${sharedT} = ${sharedT}(0.0);
      var wv: ${sharedT} = ${sharedT}(0.0);
      if (gK < params.K) {
        if (validRowX) {
          xv = ${sharedT}(X[xRowOff + gK]);
        }
        if (validRowW) {
          wv = ${sharedT}(W[wRowOff + gK]);
        }
      }
      sX[sharedIdx] = xv;
      sW[sharedIdx] = wv;
    }

    workgroupBarrier();

    // 4x4 outer-product register-blocked accumulation strictly in FP32
    for (var k: u32 = 0u; k < TILE_K; k = k + 1u) {
      let kOff = k * 64u;
      let bVec = vec4<f32>(
        f32(sW[kOff + cBase]),
        f32(sW[kOff + cBase + 1u]),
        f32(sW[kOff + cBase + 2u]),
        f32(sW[kOff + cBase + 3u]),
      );
      acc0 = fma(vec4<f32>(f32(sX[kOff + rBase])),      bVec, acc0);
      acc1 = fma(vec4<f32>(f32(sX[kOff + rBase + 1u])), bVec, acc1);
      acc2 = fma(vec4<f32>(f32(sX[kOff + rBase + 2u])), bVec, acc2);
      acc3 = fma(vec4<f32>(f32(sX[kOff + rBase + 3u])), bVec, acc3);
    }

    workgroupBarrier();
  }

  // Load 4 biases once per thread if enabled
  var biasVec = vec4<f32>(0.0);
  if (params.hasBias != 0u) {
    if (outColBase < params.N) { biasVec.x = f32(Bias[params.biasOffset + outColBase]); }
    if (outColBase + 1u < params.N) { biasVec.y = f32(Bias[params.biasOffset + outColBase + 1u]); }
    if (outColBase + 2u < params.N) { biasVec.z = f32(Bias[params.biasOffset + outColBase + 2u]); }
    if (outColBase + 3u < params.N) { biasVec.w = f32(Bias[params.biasOffset + outColBase + 3u]); }
  }

  // Store 4x4 tile with exact bounds guards
  let rows = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    let gRow = outRowBase + r;
    if (gRow < params.M) {
      var v = rows[r] + biasVec;
      if (params.applyGelu != 0u) {
        v = vec4<f32>(gelu_f32(v.x), gelu_f32(v.y), gelu_f32(v.z), gelu_f32(v.w));
      }
      let yBase = params.yOffset + gRow * params.N + outColBase;
      if (outColBase < params.N) { Y[yBase] = ${outT}(v.x); }
      if (outColBase + 1u < params.N) { Y[yBase + 1u] = ${outT}(v.y); }
      if (outColBase + 2u < params.N) { Y[yBase + 2u] = ${outT}(v.z); }
      if (outColBase + 3u < params.N) { Y[yBase + 3u] = ${outT}(v.w); }
    }
  }
}
`;
}

/**
 * 3. LayerNorm in strict FP32 (two-pass mean & variance, uniform workgroupBarrier()).
 *    Reads H (fp32 or fp16) and writes normalized output (act precision).
 * Storage bindings: 4 (X, Gamma, Beta, Y) + 1 uniform = 5 total.
 */
export function buildLayerNormShader({ useF16 = true, hPrecision = 'fp32', outPrecision = 'act' } = {}) {
  const inT = hType(hPrecision, useF16);
  const wT = actType(useF16);
  const outT = outPrecision === 'fp32' ? 'f32' : actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  rows: u32,
  dModel: u32,
  eps: f32,
  gammaOffset: u32,
  betaOffset: u32,
  xOffset: u32,
  yOffset: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${inT}>;
@group(0) @binding(2) var<storage, read> Gamma: array<${wT}>;
@group(0) @binding(3) var<storage, read> Beta: array<${wT}>;
@group(0) @binding(4) var<storage, read_write> Y: array<${outT}>;

var<workgroup> sReduce: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let row = wg.x;
  let tid = lid.x;
  let d = params.dModel;
  let rowBase = params.xOffset + row * d;

  // Pass 1: Mean in FP32
  var localSum: f32 = 0.0;
  if (row < params.rows) {
    for (var i: u32 = tid; i < d; i = i + 256u) {
      localSum = localSum + f32(X[rowBase + i]);
    }
  }
  sReduce[tid] = localSum;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      sReduce[tid] = sReduce[tid] + sReduce[tid + stride];
    }
    workgroupBarrier();
  }
  let mean = sReduce[0] / f32(d);
  workgroupBarrier();

  // Pass 2: Variance in FP32 (avoids catastrophic cancellation E[x^2] - E[x]^2)
  var localVar: f32 = 0.0;
  if (row < params.rows) {
    for (var i: u32 = tid; i < d; i = i + 256u) {
      let diff = f32(X[rowBase + i]) - mean;
      localVar = localVar + diff * diff;
    }
  }
  sReduce[tid] = localVar;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      sReduce[tid] = sReduce[tid] + sReduce[tid + stride];
    }
    workgroupBarrier();
  }
  let invStd = inverseSqrt(sReduce[0] / f32(d) + params.eps);

  // Pass 3: Normalize & scale
  if (row < params.rows) {
    let outBase = params.yOffset + row * d;
    for (var i: u32 = tid; i < d; i = i + 256u) {
      let norm = (f32(X[rowBase + i]) - mean) * invStd;
      let val = norm * f32(Gamma[params.gammaOffset + i]) + f32(Beta[params.betaOffset + i]);
      Y[outBase + i] = ${outT}(val);
    }
  }
}
`;
}

/**
 * 4. Standalone FP32 GELU (with tanh input clamped to [-10, 10] to prevent overflow).
 *    Supports out-of-place (2 storage bindings) or in-place (1 storage binding, zero aliasing).
 */
export function buildGeluShader({ useF16 = true, inPlace = false } = {}) {
  const t = actType(useF16);
  if (inPlace) {
    return `${f16Preamble(useF16)}
struct Params {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> Data: array<${t}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) {
    return;
  }
  let x = f32(Data[i]);
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  Data[i] = ${t}(0.5 * x * (1.0 + tanh(inner)));
}
`;
  }
  return `${f16Preamble(useF16)}
struct Params {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${t}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${t}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) {
    return;
  }
  let x = f32(X[i]);
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  Y[i] = ${t}(0.5 * x * (1.0 + tanh(inner)));
}
`;
}

/**
 * 5. Residual Add: H_out = H_in + Delta (NO clamp(H_k)! Configurable FP32 or FP16 H buffers).
 * Storage bindings: 3 + 1 uniform = 4 total.
 */
export function buildResidualAddShader({ useF16 = true, hPrecision = 'fp32', deltaPrecision = 'act' } = {}) {
  const ht = hType(hPrecision, useF16);
  const dt = deltaPrecision === 'fp32' ? 'f32' : actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  count: u32,
  hInOffset: u32,
  deltaOffset: u32,
  hOutOffset: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> HIn: array<${ht}>;
@group(0) @binding(2) var<storage, read> Delta: array<${dt}>;
@group(0) @binding(3) var<storage, read_write> HOut: array<${ht}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) {
    return;
  }
  let sum = f32(HIn[params.hInOffset + i]) + f32(Delta[params.deltaOffset + i]);
  HOut[params.hOutOffset + i] = ${ht}(sum);
}
`;
}

/**
 * 6. Add Sinusoidal Positional Embeddings: H_out = ConvOut + PosEmb.
 * Storage bindings: 3 + 1 uniform = 4 total.
 */
export function buildAddPosShader({ useF16 = true, hPrecision = 'fp32' } = {}) {
  const inT = actType(useF16);
  const ht = hType(hPrecision, useF16);
  return `${f16Preamble(useF16)}
struct Params {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${inT}>;
@group(0) @binding(2) var<storage, read> Pos: array<${inT}>;
@group(0) @binding(3) var<storage, read_write> HOut: array<${ht}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) {
    return;
  }
  HOut[i] = ${ht}(f32(X[i]) + f32(Pos[i]));
}
`;
}

/**
 * 7. Conv1D (k=3, padding=1, stride=1 or 2) + Bias + FP32 GELU.
 *    Input layout:  [C_in, T_in]
 *    Weight layout: [C_out, C_in, 3]
 *    Output layout: if transposeOut == 0 -> [C_out, T_out]; if transposeOut == 1 -> [T_out, C_out]
 * Storage bindings: 4 (X, W, Bias, Y) + 1 uniform = 5 total.
 */
export function buildConv1dGeluShader({ useF16 = true } = {}) {
  const t = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  cIn: u32,
  tIn: u32,
  cOut: u32,
  tOut: u32,
  stride: u32,
  transposeOut: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${t}>;
@group(0) @binding(2) var<storage, read> W: array<${t}>;
@group(0) @binding(3) var<storage, read> Bias: array<${t}>;
@group(0) @binding(4) var<storage, read_write> Y: array<${t}>;

fn gelu_f32(x: f32) -> f32 {
  let inner = clamp(0.7978845608 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  return 0.5 * x * (1.0 + tanh(inner));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let tOutIdx = gid.x;
  let co = gid.y;
  if (tOutIdx >= params.tOut || co >= params.cOut) {
    return;
  }

  let center = i32(tOutIdx * params.stride);
  let tInI32 = i32(params.tIn);
  var acc: f32 = f32(Bias[co]);
  let wBaseCo = co * params.cIn * 3u;

  for (var ci: u32 = 0u; ci < params.cIn; ci = ci + 1u) {
    let xBaseCi = ci * params.tIn;
    let wBase = wBaseCo + ci * 3u;
    for (var k: i32 = 0; k < 3; k = k + 1) {
      let ti = center + k - 1;
      if (ti >= 0 && ti < tInI32) {
        acc = acc + f32(X[xBaseCi + u32(ti)]) * f32(W[wBase + u32(k)]);
      }
    }
  }

  let outVal = ${t}(gelu_f32(acc));
  if (params.transposeOut != 0u) {
    Y[tOutIdx * params.cOut + co] = outVal;
  } else {
    Y[co * params.tOut + tOutIdx] = outVal;
  }
}
`;
}

/**
 * 8. FlashAttention-2 with Online Softmax in FP32 and DOUBLE OOB/All-Masked Guard.
 *
 * Profiles:
 * - '16x32' (16 KiB Fallback): B_r=16, B_c=32, d_h=64, workgroup_size(128) = 16 rows x 8 threads/row.
 *   O_i lives strictly in 8 per-thread f32 registers!
 *   Workgroup shared memory (with f16 Q/K/V):
 *     sQ (2,048 B) + sK (4,096 B) + sV (4,096 B) + sS (2,048 B) + sM (64 B) + sL (64 B)
 *     + sAlpha (64 B) + sActive (64 B) = 12,544 B = 12.25 KiB < 16 KiB!
 * - '32x32' (32 KiB Primary): B_r=32, B_c=32, d_h=64, workgroup_size(256) = 32 rows x 8 threads/row.
 *   O_i also uses per-thread f32 registers (or 24.25 KiB with sO), keeping shared memory at
 *   16,896 B = 16.50 KiB < 32 KiB with zero bank-conflict pressure!
 *
 * Storage bindings: 4 (Q, K, V, Out) + 1 uniform = 5 total.
 * Layout: Q [seqLenQ, numHeads * 64], K [seqLenKV, numHeads * 64], V [seqLenKV, numHeads * 64]
 */
export function buildFlashAttentionShader({ useF16 = true, profile = '16x32' } = {}) {
  const is32 = profile === '32x32';
  const BR = is32 ? 32 : 16;
  const BC = 32;
  const WG_SIZE = BR * 8; // 256 for 32x32, 128 for 16x32
  const actT = actType(useF16);
  const sharedQKV = useF16 ? 'f16' : 'f32';

  return `${f16Preamble(useF16)}
struct Params {
  seqLenQ: u32,
  seqLenKV: u32,
  numHeads: u32,
  headDim: u32,     // 64
  isCausal: u32,
  invSqrtD: f32,
  kOffset: u32,     // Element offset into K buffer (for KV-cache layer slicing)
  vOffset: u32,     // Element offset into V buffer
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> Q: array<${actT}>;
@group(0) @binding(2) var<storage, read> K: array<${actT}>;
@group(0) @binding(3) var<storage, read> V: array<${actT}>;
@group(0) @binding(4) var<storage, read_write> Out: array<${actT}>;

const BR: u32 = ${BR}u;
const BC: u32 = ${BC}u;
const DH: u32 = 64u;
const THREADS_PER_ROW: u32 = 8u;
const DIMS_PER_THREAD: u32 = 8u; // 8 * 8 = 64

var<workgroup> sQ: array<${sharedQKV}, ${BR * 64}>;
var<workgroup> sK: array<${sharedQKV}, ${BC * 64}>;
var<workgroup> sV: array<${sharedQKV}, ${BC * 64}>;
var<workgroup> sS: array<f32, ${BR * BC}>;
var<workgroup> sM: array<f32, ${BR}>;
var<workgroup> sL: array<f32, ${BR}>;
var<workgroup> sAlpha: array<f32, ${BR}>;
var<workgroup> sTileValid: array<u32, ${BR}>;

@compute @workgroup_size(${WG_SIZE}, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid = lid.x;
  let r = tid / THREADS_PER_ROW;       // 0..BR-1
  let lane = tid % THREADS_PER_ROW;    // 0..7
  let head = wg.y;
  let qTileStart = wg.x * BR;
  let qRow = qTileStart + r;
  let dModel = params.numHeads * DH;
  let headOffset = head * DH;

  // Register-resident output tile O_i (8 f32 registers per thread -> 12.25 KiB workgroup in 16x32!)
  var acc: array<f32, 8>;
  for (var u: u32 = 0u; u < DIMS_PER_THREAD; u = u + 1u) {
    acc[u] = 0.0;
  }

  // Initialize running softmax stats
  if (lane == 0u) {
    sM[r] = -1e30;
    sL[r] = 0.0;
  }

  // Load Q tile [BR, 64] cooperatively (each thread loads 8 dims of its own row)
  let qElemBase = qRow * dModel + headOffset + lane * DIMS_PER_THREAD;
  for (var u: u32 = 0u; u < DIMS_PER_THREAD; u = u + 1u) {
    var val: ${sharedQKV} = ${sharedQKV}(0.0);
    if (qRow < params.seqLenQ) {
      val = ${sharedQKV}(Q[qElemBase + u]);
    }
    sQ[r * DH + lane * DIMS_PER_THREAD + u] = val;
  }

  workgroupBarrier();

  let numKvTiles = (params.seqLenKV + BC - 1u) / BC;
  let totalKvElems = BC * DH; // 2048

  for (var j: u32 = 0u; j < numKvTiles; j = j + 1u) {
    let kvStart = j * BC;

    // Cooperative load of K and V tiles [BC=32, 64]
    for (var idx: u32 = tid; idx < totalKvElems; idx = idx + ${WG_SIZE}u) {
      let c = idx / DH;
      let dIdx = idx % DH;
      let kvRow = kvStart + c;
      var kVal: ${sharedQKV} = ${sharedQKV}(0.0);
      var vVal: ${sharedQKV} = ${sharedQKV}(0.0);
      if (kvRow < params.seqLenKV) {
        let off = kvRow * dModel + headOffset + dIdx;
        kVal = ${sharedQKV}(K[params.kOffset + off]);
        vVal = ${sharedQKV}(V[params.vOffset + off]);
      }
      sK[idx] = kVal;
      sV[idx] = vVal;
    }

    workgroupBarrier();

    // Compute 4 columns of S[r, c] per thread (8 threads * 4 cols = 32 cols = BC)
    for (var sub: u32 = 0u; sub < 4u; sub = sub + 1u) {
      let c = lane * 4u + sub;
      let kvCol = kvStart + c;
      var dotVal: f32 = 0.0;
      let qOff = r * DH;
      let kOff = c * DH;
      for (var dIdx: u32 = 0u; dIdx < DH; dIdx = dIdx + 1u) {
        dotVal = dotVal + f32(sQ[qOff + dIdx]) * f32(sK[kOff + dIdx]);
      }
      // Guard 1: Branchless OOB (T=1500 % 32 = 28) & causal mask BEFORE exp()
      let isValid = (qRow < params.seqLenQ) && (kvCol < params.seqLenKV) && ((params.isCausal == 0u) || (kvCol <= qRow));
      let score = select(-1e30, dotVal * params.invSqrtD, isValid);
      sS[r * BC + c] = score;
    }

    workgroupBarrier();

    // Online Softmax row update (lane 0 per row) with Guard 2: all-masked tile check!
    if (lane == 0u) {
      let sBase = r * BC;
      var mBlock: f32 = -1e30;
      for (var c: u32 = 0u; c < BC; c = c + 1u) {
        mBlock = max(mBlock, sS[sBase + c]);
      }
      if (mBlock > -1e29) {
        let mPrev = sM[r];
        let mNew = max(mPrev, mBlock);
        let alpha = exp(mPrev - mNew);
        var lBlock: f32 = 0.0;
        for (var c: u32 = 0u; c < BC; c = c + 1u) {
          let sc = sS[sBase + c];
          let p = select(0.0, exp(sc - mNew), sc > -1e29);
          sS[sBase + c] = p;
          lBlock = lBlock + p;
        }
        sM[r] = mNew;
        sL[r] = sL[r] * alpha + lBlock;
        sAlpha[r] = alpha;
        sTileValid[r] = 1u;
      } else {
        // All-masked tile (e.g., future causal block or OOB qRow): keep state intact!
        sAlpha[r] = 1.0;
        sTileValid[r] = 0u;
      }
    }

    workgroupBarrier();

    // Rescale register O_i and accumulate P * V in FP32
    if (sTileValid[r] != 0u) {
      let alpha = sAlpha[r];
      let sBase = r * BC;
      for (var u: u32 = 0u; u < DIMS_PER_THREAD; u = u + 1u) {
        var oVal = acc[u] * alpha;
        let dIdx = lane * DIMS_PER_THREAD + u;
        for (var c: u32 = 0u; c < BC; c = c + 1u) {
          oVal = oVal + sS[sBase + c] * f32(sV[c * DH + dIdx]);
        }
        acc[u] = oVal;
      }
    }

    workgroupBarrier();
  }

  // Final normalization O_i / l_i and store
  if (qRow < params.seqLenQ) {
    let invL = 1.0 / max(sL[r], 1e-20);
    let outBase = qRow * dModel + headOffset + lane * DIMS_PER_THREAD;
    for (var u: u32 = 0u; u < DIMS_PER_THREAD; u = u + 1u) {
      Out[outBase + u] = ${actT}(acc[u] * invL);
    }
  }
}
`;
}

/**
 * 9. Decoder M=1 Q4_0 SoA GEMV with FP32 workgroup tree reduction (no subgroups required).
 *    Supports rowOffset & numRows for lang=auto pos=0 (rowOffset=50259, numRows=99|100),
 *    plus configurable input/output precision ('fp32' or 'act' f16) for FP16 KV-cache.
 * Storage bindings: 5 (X, qs, scales, Bias, Y) + 1 uniform = 6 total (5 storage <= C3 limit!).
 */
export function buildMatvecQ4Shader({ useF16 = true, inPrecision = 'fp32', outPrecision = 'fp32' } = {}) {
  const bT = actType(useF16);
  const inT = inPrecision === 'act' ? actType(useF16) : 'f32';
  const outT = outPrecision === 'act' ? actType(useF16) : 'f32';
  return `${f16Preamble(useF16)}
struct Params {
  numRows: u32,
  K: u32,
  rowOffset: u32,
  hasBias: u32,
  qsGroupOffset: u32,
  scaleGroupOffset: u32,
  biasOffset: u32,
  yOffset: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${inT}>;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
${scaleBindingDecl(3, useF16)}
@group(0) @binding(4) var<storage, read> Bias: array<${bT}>;
@group(0) @binding(5) var<storage, read_write> Y: array<${outT}>;

var<workgroup> sPartial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let localRow = wg.x;
  let tid = lid.x;
  let row = params.rowOffset + localRow;
  let groupsPerRow = params.K / 32u;

  var acc: f32 = 0.0;
  if (localRow < params.numRows) {
    let rowGroupBase = row * groupsPerRow;
    for (var g: u32 = tid; g < groupsPerRow; g = g + 64u) {
      let gIdx = rowGroupBase + g;
      let packed = qs[params.qsGroupOffset + gIdx];
      let s = ${readScaleExpr('params.scaleGroupOffset + gIdx', useF16)};
      let xBase = g * 32u;

      var groupSum: f32 = 0.0;
      for (var w: u32 = 0u; w < 4u; w = w + 1u) {
        let word = packed[w];
        let subX = xBase + w * 8u;
        for (var n: u32 = 0u; n < 8u; n = n + 1u) {
          let q = (word >> (n * 4u)) & 0xfu;
          groupSum = groupSum + f32(X[subX + n]) * (f32(q) - 8.0);
        }
      }
      acc = acc + groupSum * s;
    }
  }

  sPartial[tid] = acc;
  workgroupBarrier();

  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      sPartial[tid] = sPartial[tid] + sPartial[tid + stride];
    }
    workgroupBarrier();
  }

  if (tid == 0u && localRow < params.numRows) {
    var outVal = sPartial[0];
    if (params.hasBias != 0u) {
      outVal = outVal + f32(Bias[params.biasOffset + row]);
    }
    Y[params.yOffset + localRow] = ${outT}(outVal);
  }
}
`;
}

/**
 * 9b. Decoder M=1 Q8_0 SoA GEMV with FP32 workgroup tree reduction (high-accuracy W_E = W_lm option).
 *     Each group of 32 int8 weights = 8 u32 words (32 B) + 1 f16 scale (2 B).
 *     Uses portable WGSL extractBits(bitcast<i32>(word), b*8u, 8u) for exact signed int8 unpacking.
 * Storage bindings: 5 (X, qs, scales, Bias, Y) + 1 uniform = 6 total (5 storage <= C3 limit!).
 */
export function buildMatvecQ8Shader({ useF16 = true, inPrecision = 'fp32', outPrecision = 'fp32' } = {}) {
  const bT = actType(useF16);
  const inT = inPrecision === 'act' ? actType(useF16) : 'f32';
  const outT = outPrecision === 'act' ? actType(useF16) : 'f32';
  return `${f16Preamble(useF16)}
struct Params {
  numRows: u32,
  K: u32,
  rowOffset: u32,
  hasBias: u32,
  qsGroupOffset: u32,
  scaleGroupOffset: u32,
  biasOffset: u32,
  yOffset: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> X: array<${inT}>;
@group(0) @binding(2) var<storage, read> qs: array<u32>;
${scaleBindingDecl(3, useF16)}
@group(0) @binding(4) var<storage, read> Bias: array<${bT}>;
@group(0) @binding(5) var<storage, read_write> Y: array<${outT}>;

var<workgroup> sPartial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let localRow = wg.x;
  let tid = lid.x;
  let row = params.rowOffset + localRow;
  let groupsPerRow = params.K / 32u;

  var acc: f32 = 0.0;
  if (localRow < params.numRows) {
    let rowGroupBase = row * groupsPerRow;
    for (var g: u32 = tid; g < groupsPerRow; g = g + 64u) {
      let gIdx = rowGroupBase + g;
      let wordBase = (params.qsGroupOffset + gIdx) * 8u;
      let s = ${readScaleExpr('params.scaleGroupOffset + gIdx', useF16)};
      let xBase = g * 32u;

      var groupSum: f32 = 0.0;
      for (var w: u32 = 0u; w < 8u; w = w + 1u) {
        let wordI32 = bitcast<i32>(qs[wordBase + w]);
        let subX = xBase + w * 4u;
        let q0 = f32(extractBits(wordI32, 0u, 8u));
        let q1 = f32(extractBits(wordI32, 8u, 8u));
        let q2 = f32(extractBits(wordI32, 16u, 8u));
        let q3 = f32(extractBits(wordI32, 24u, 8u));
        groupSum = groupSum
          + f32(X[subX]) * q0
          + f32(X[subX + 1u]) * q1
          + f32(X[subX + 2u]) * q2
          + f32(X[subX + 3u]) * q3;
      }
      acc = acc + groupSum * s;
    }
  }

  sPartial[tid] = acc;
  workgroupBarrier();

  for (var stride: u32 = 32u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      sPartial[tid] = sPartial[tid] + sPartial[tid + stride];
    }
    workgroupBarrier();
  }

  if (tid == 0u && localRow < params.numRows) {
    var outVal = sPartial[0];
    if (params.hasBias != 0u) {
      outVal = outVal + f32(Bias[params.biasOffset + row]);
    }
    Y[params.yOffset + localRow] = ${outT}(outVal);
  }
}
`;
}

/**
 * 10b. Tied Embedding Lookup (Q8_0 SoA W_E) + Decoder Positional Embedding -> DEC_H (f32).
 * Storage bindings: 4 (qs, scales, DecPos, OutH) + 1 uniform = 5 total.
 */
export function buildEmbedLookupQ8Shader({ useF16 = true } = {}) {
  const posT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  tokenId: u32,
  pos: u32,
  dModel: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qs: array<u32>;
${scaleBindingDecl(2, useF16)}
@group(0) @binding(3) var<storage, read> DecPos: array<${posT}>;
@group(0) @binding(4) var<storage, read_write> OutH: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let groupsPerRow = params.dModel / 32u;
  if (g >= groupsPerRow) {
    return;
  }
  let gIdx = params.tokenId * groupsPerRow + g;
  let wordBase = gIdx * 8u;
  let s = ${readScaleExpr('gIdx', useF16)};
  let baseCol = g * 32u;
  let posBase = params.pos * params.dModel + baseCol;

  for (var w: u32 = 0u; w < 8u; w = w + 1u) {
    let wordI32 = bitcast<i32>(qs[wordBase + w]);
    let sub = w * 4u;
    OutH[baseCol + sub]      = s * f32(extractBits(wordI32, 0u, 8u))  + f32(DecPos[posBase + sub]);
    OutH[baseCol + sub + 1u] = s * f32(extractBits(wordI32, 8u, 8u))  + f32(DecPos[posBase + sub + 1u]);
    OutH[baseCol + sub + 2u] = s * f32(extractBits(wordI32, 16u, 8u)) + f32(DecPos[posBase + sub + 2u]);
    OutH[baseCol + sub + 3u] = s * f32(extractBits(wordI32, 24u, 8u)) + f32(DecPos[posBase + sub + 3u]);
  }
}
`;
}

/**
 * 10. Tied Embedding Lookup (Q4_0 SoA W_E) + Decoder Positional Embedding -> DEC_H (f32).
 * Storage bindings: 4 (qs, scales, DecPos, OutH) + 1 uniform = 5 total.
 */
export function buildEmbedLookupQ4Shader({ useF16 = true } = {}) {
  const posT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  tokenId: u32,
  pos: u32,
  dModel: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
${scaleBindingDecl(2, useF16)}
@group(0) @binding(3) var<storage, read> DecPos: array<${posT}>;
@group(0) @binding(4) var<storage, read_write> OutH: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g = gid.x;
  let groupsPerRow = params.dModel / 32u;
  if (g >= groupsPerRow) {
    return;
  }
  let gIdx = params.tokenId * groupsPerRow + g;
  let packed = qs[gIdx];
  let s = ${readScaleExpr('gIdx', useF16)};
  let baseCol = g * 32u;
  let posBase = params.pos * params.dModel + baseCol;

  for (var w: u32 = 0u; w < 4u; w = w + 1u) {
    let word = packed[w];
    let sub = w * 8u;
    for (var n: u32 = 0u; n < 8u; n = n + 1u) {
      let q = (word >> (n * 4u)) & 0xfu;
      let emb = s * (f32(q) - 8.0);
      OutH[baseCol + sub + n] = emb + f32(DecPos[posBase + sub + n]);
    }
  }
}
`;
}

/**
 * 11. Logit Masking + GPU Argmax (single-pass reduction for vocab <= 65536).
 *
 * Enforces:
 * - idx < vocabSize guard so zero-padded V..V_pad-1 rows NEVER win argmax!
 * - skipStaticMask != 0 on pos=0 (lang=auto) so language tokens are NOT suppressed!
 * - dynamic bannedIds[64] (begin_suppress_tokens at pos=3, no_repeat_ngram).
 * Storage bindings: 4 (Logits, StaticBitmask, BannedIds, ArgmaxOut) + 1 uniform = 5 total.
 */
export function buildLogitMaskArgmaxShader() {
  return `
struct Params {
  vocabSize: u32,
  vocabSizePadded: u32,
  skipStaticMask: u32,
  bannedCount: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> Logits: array<f32>;
@group(0) @binding(2) var<storage, read> StaticBitmask: array<u32>;
@group(0) @binding(3) var<storage, read> BannedIds: array<u32>;
@group(0) @binding(4) var<storage, read_write> ArgmaxOut: array<u32>; // [0]=bestId, [1]=bitcast<u32>(bestVal)

var<workgroup> sMaxVal: array<f32, 256>;
var<workgroup> sMaxIdx: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var bestVal: f32 = -3.4e38;
  var bestIdx: u32 = 0u;

  for (var i: u32 = tid; i < params.vocabSizePadded; i = i + 256u) {
    var v: f32 = -3.4e38;
    if (i < params.vocabSize) {
      v = Logits[i];
      if (params.skipStaticMask == 0u) {
        let word = StaticBitmask[i >> 5u];
        if (((word >> (i & 31u)) & 1u) != 0u) {
          v = -3.4e38;
        }
      }
      for (var b: u32 = 0u; b < params.bannedCount; b = b + 1u) {
        if (BannedIds[b] == i) {
          v = -3.4e38;
        }
      }
    }
    Logits[i] = v;
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i;
    }
  }

  sMaxVal[tid] = bestVal;
  sMaxIdx[tid] = bestIdx;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      let otherVal = sMaxVal[tid + stride];
      let otherIdx = sMaxIdx[tid + stride];
      if (otherVal > sMaxVal[tid] || (otherVal == sMaxVal[tid] && otherIdx < sMaxIdx[tid])) {
        sMaxVal[tid] = otherVal;
        sMaxIdx[tid] = otherIdx;
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    ArgmaxOut[0] = sMaxIdx[0];
    ArgmaxOut[1] = bitcast<u32>(sMaxVal[0]);
  }
}
`;
}

/**
 * 12. Exact 400-point DFT Log-Mel STFT in FP32 (NOT 512-pt FFT!).
 *     Computes power spectrum over 201 bins (0..200) using exact Hann window,
 *     applies [nMels, 201] Mel filterbank, and log10(max(x, 1e-10)) in FP32.
 * Storage bindings: 4 (AudioPcm, HannWindow, MelFilters, MelOut) + 1 uniform = 5 total.
 */
export function buildStftMelShader({ useF16 = true } = {}) {
  const outT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  numFrames: u32,   // 3000
  nMels: u32,       // 80 (Small) or 128 (Turbo)
  nFft: u32,        // 400
  hopLength: u32,   // 160
  pcmLen: u32,      // padded PCM length
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> AudioPcm: array<f32>;
@group(0) @binding(2) var<storage, read> HannWindow: array<f32>;
@group(0) @binding(3) var<storage, read> MelFilters: array<f32>; // [nMels, 201]
@group(0) @binding(4) var<storage, read_write> MelOut: array<${outT}>; // [nMels, numFrames]

var<workgroup> sFrame: array<f32, 400>;
var<workgroup> sPower: array<f32, 201>;

const TWO_PI: f32 = 6.283185307179586;
const INV_LN10: f32 = 0.4342944819032518;

@compute @workgroup_size(256, 1, 1)
fn main(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let frame = wg.x;
  let tid = lid.x;
  if (frame >= params.numFrames) {
    return;
  }

  // Load & window 400 samples into workgroup memory
  let start = frame * params.hopLength;
  for (var n: u32 = tid; n < params.nFft; n = n + 256u) {
    let idx = start + n;
    var sample: f32 = 0.0;
    if (idx < params.pcmLen) {
      sample = AudioPcm[idx];
    }
    sFrame[n] = sample * HannWindow[n];
  }
  workgroupBarrier();

  // Exact 400-point DFT for bins k = 0..200 in FP32
  if (tid <= 200u) {
    var re: f32 = 0.0;
    var im: f32 = 0.0;
    let angleStep = -TWO_PI * f32(tid) / f32(params.nFft);
    for (var n: u32 = 0u; n < params.nFft; n = n + 1u) {
      let ang = angleStep * f32(n);
      let s = sFrame[n];
      re = re + s * cos(ang);
      im = im + s * sin(ang);
    }
    sPower[tid] = re * re + im * im;
  }
  workgroupBarrier();

  // Mel projection + log10(max(x, 1e-10)) strictly in FP32
  if (tid < params.nMels) {
    let melBase = tid * 201u;
    var energy: f32 = 0.0;
    for (var k: u32 = 0u; k < 201u; k = k + 1u) {
      energy = energy + MelFilters[melBase + k] * sPower[k];
    }
    let log10Val = log(max(energy, 1e-10)) * INV_LN10;
    MelOut[tid * params.numFrames + frame] = ${outT}(log10Val);
  }
}
`;
}

/**
 * 13. KV-Cache Append kernel: writes K and V projections into static KV cache slice.
 * Storage bindings: 4 (KIn, VIn, KCache, VCache) + 1 uniform = 5 total.
 */
export function buildKvCacheAppendShader({ useF16 = true, inPrecision = 'act' } = {}) {
  const inT = inPrecision === 'fp32' ? 'f32' : actType(useF16);
  const cacheT = actType(useF16);
  return `${f16Preamble(useF16)}
struct Params {
  count: u32,
  dstOffset: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> KIn: array<${inT}>;
@group(0) @binding(2) var<storage, read> VIn: array<${inT}>;
@group(0) @binding(3) var<storage, read_write> KCache: array<${cacheT}>;
@group(0) @binding(4) var<storage, read_write> VCache: array<${cacheT}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) {
    return;
  }
  KCache[params.dstOffset + i] = ${cacheT}(f32(KIn[i]));
  VCache[params.dstOffset + i] = ${cacheT}(f32(VIn[i]));
}
`;
}

/**
 * Catalog helper returning all kernel descriptors for static audit & M1 compilation checks.
 */
export function getKernelCatalog(options = {}) {
  const useF16 = options.useF16 ?? true;
  const hPrecision = options.hPrecision ?? 'fp32';
  const attentionProfile = options.attentionProfile ?? '16x32';

  return {
    stft_mel_f32: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildStftMelShader({ useF16 }),
    },
    conv1d_gelu: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildConv1dGeluShader({ useF16 }),
    },
    add_pos: {
      storageBindings: 3,
      uniformBindings: 1,
      code: buildAddPosShader({ useF16, hPrecision }),
    },
    q4_dequant: {
      storageBindings: 3,
      uniformBindings: 1,
      code: buildQ4DequantShader({ useF16 }),
    },
    q8_dequant: {
      storageBindings: 3,
      uniformBindings: 1,
      code: buildQ8DequantShader({ useF16 }),
    },
    gemm_f32_acc: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildGemmShader({ useF16, outPrecision: 'act' }),
    },
    layernorm_f32: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildLayerNormShader({ useF16, hPrecision, outPrecision: 'act' }),
    },
    gelu_f32: {
      storageBindings: 2,
      uniformBindings: 1,
      code: buildGeluShader({ useF16 }),
    },
    residual_add: {
      storageBindings: 3,
      uniformBindings: 1,
      code: buildResidualAddShader({ useF16, hPrecision, deltaPrecision: 'act' }),
    },
    flash_attention_16x32: {
      storageBindings: 4,
      uniformBindings: 1,
      workgroupBytesF16: 12544,
      code: buildFlashAttentionShader({ useF16, profile: '16x32' }),
    },
    flash_attention_32x32: {
      storageBindings: 4,
      uniformBindings: 1,
      workgroupBytesF16: 16896,
      code: buildFlashAttentionShader({ useF16, profile: '32x32' }),
    },
    flash_attention_active: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildFlashAttentionShader({ useF16, profile: attentionProfile }),
    },
    kv_cache_append: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildKvCacheAppendShader({ useF16, inPrecision: 'act' }),
    },
    matvec_q4_f32_acc: {
      storageBindings: 5,
      uniformBindings: 1,
      code: buildMatvecQ4Shader({ useF16 }),
    },
    matvec_q8_f32_acc: {
      storageBindings: 5,
      uniformBindings: 1,
      code: buildMatvecQ8Shader({ useF16 }),
    },
    embed_lookup_q4: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildEmbedLookupQ4Shader({ useF16 }),
    },
    embed_lookup_q8: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildEmbedLookupQ8Shader({ useF16 }),
    },
    logit_mask_argmax: {
      storageBindings: 4,
      uniformBindings: 1,
      code: buildLogitMaskArgmaxShader(),
    },
  };
}
