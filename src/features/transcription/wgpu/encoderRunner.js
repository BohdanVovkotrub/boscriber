/**
 * Whisper WebGPU Encoder Runner (Stage 21.3 Small Resident + Stage 21.4 Large-v3 Turbo OPFS 2-Slot Streaming).
 *
 * Key invariants:
 * - Parameterized entirely by modelConfig (Whisper Small, Large-v3 Turbo, or micro test config).
 * - Resident mode (Small): preloaded static GPUBuffers for all L_enc layers.
 * - OPFS k-2 Streaming mode (Large-v3 Turbo): 2 static GPU slots (SlotA / SlotB),
 *   strict 1 layer = 1 CommandBuffer submission policy, zero per-layer buffer allocations.
 * - Configurable H_A/H_B precision ('fp32' default, 'fp16' opt-in), Attention profile ('32x32'|'16x32'),
 *   and FFN strategy ('2B-Full'|'2B-LowMem').
 * - Lazy pipeline compilation: compiles ONLY Encoder pipelines on demand (Errata C5).
 */

import {
  buildAddPosShader,
  buildConv1dGeluShader,
  buildFlashAttentionShader,
  buildGemmShader,
  buildLayerNormShader,
  buildQ4DequantShader,
  buildQ8DequantShader,
  buildResidualAddShader,
} from './shaders.js';
import {
  alignUp,
  computeEncoderLayerLayout,
  packFloat32ToFloat16Array,
  packLayerWeightsToBinary,
} from './weightLayout.js';
import { writeBufferChunked } from './bufferManager.js';
import { runDoubleBufferedLayerPipeline } from './opfsWeightStore.js';
import { STORAGE_ALIGNMENT_BYTES } from './modelConfig.js';

function packActArray(f32, useF16) {
  return useF16 ? packFloat32ToFloat16Array(f32) : new Float32Array(f32);
}

export class WhisperEncoderRunner {
  constructor(gpuCtx, pool, cfg, runtimeOpts) {
    this.gpuCtx = gpuCtx;
    this.pool = pool;
    this.cfg = cfg;
    this.runtimeOpts = runtimeOpts;
    this.layerLayout = computeEncoderLayerLayout(cfg, runtimeOpts.weightQuant);
    this.stemBuffers = null;
    this.residentLayerBuffers = null;
    this.dummyBiasBuf = null;
    this.pipelines = null;
    this.uniformSlotIndex = 0;
  }

  /**
   * Lazy/phased compilation: compiles only Encoder WGSL pipelines.
   */
  async compilePipelines() {
    if (this.pipelines) return this.pipelines;
    const useF16 = this.gpuCtx.useF16;
    const hPrecision = this.runtimeOpts.hBufferPrecision;
    const attnProfile = this.gpuCtx.diagnostics?.selectedAttentionProfile ?? '16x32';

    const entries = [
      ['conv1d_gelu', buildConv1dGeluShader({ useF16 })],
      ['add_pos', buildAddPosShader({ useF16, hPrecision })],
      ['layernorm_enc', buildLayerNormShader({ useF16, hPrecision, outPrecision: 'act' })],
      ['layernorm_post', buildLayerNormShader({ useF16, hPrecision, outPrecision: 'fp32' })],
      ['gemm_act', buildGemmShader({ useF16, outPrecision: 'act' })],
      ['residual_add', buildResidualAddShader({ useF16, hPrecision, deltaPrecision: 'act' })],
      [`flash_attn_${attnProfile}`, buildFlashAttentionShader({ useF16, profile: attnProfile })],
    ];
    if (this.runtimeOpts.weightQuant === 'q4_0') {
      entries.push(['q4_dequant', buildQ4DequantShader({ useF16 })]);
    } else if (this.runtimeOpts.weightQuant === 'q8_0') {
      entries.push(['q8_dequant', buildQ8DequantShader({ useF16 })]);
    }

    const compiled = {};
    for (const [key, code] of entries) {
      compiled[key] = await this.gpuCtx.getOrCompilePipeline(key, code);
    }
    this.pipelines = compiled;
    this.attnPipeKey = `flash_attn_${attnProfile}`;
    this.attnBlockR = attnProfile === '32x32' ? 32 : 16;
    return compiled;
  }

  /**
   * Uploads FP16 stem weights (conv1, conv2, embed_positions, ln_post).
   */
  uploadStemWeights(stemWeights) {
    const useF16 = this.gpuCtx.useF16;
    const queue = this.gpuCtx.device.queue;
    const makeWeightBuf = (label, f32) => {
      const typed = packActArray(f32, useF16);
      const size = alignUp(typed.byteLength, STORAGE_ALIGNMENT_BYTES);
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `enc-stem-${label}`,
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, typed, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    };

    this.stemBuffers = {
      conv1W: makeWeightBuf('conv1-w', stemWeights['conv1.weight']),
      conv1B: makeWeightBuf('conv1-b', stemWeights['conv1.bias']),
      conv2W: makeWeightBuf('conv2-w', stemWeights['conv2.weight']),
      conv2B: makeWeightBuf('conv2-b', stemWeights['conv2.bias']),
      encPos: makeWeightBuf('enc-pos', stemWeights.embed_positions),
      lnPostW: makeWeightBuf('ln-post-w', stemWeights['layer_norm.weight']),
      lnPostB: makeWeightBuf('ln-post-b', stemWeights['layer_norm.bias']),
    };

    this.dummyBiasBuf = this.gpuCtx.createTrackedBuffer({
      label: 'enc-dummy-bias',
      size: alignUp(Math.max(this.cfg.dModel, this.cfg.dFfn) * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Direct binary upload of pre-packed FP16 stem tensors from `static.wgpu.bin`
   * (zero re-quantization or FP32 conversion overhead in browser!).
   */
  uploadStemBinary(staticBytes, stemSpecs) {
    const queue = this.gpuCtx.device.queue;
    const makeBuf = (label, spec) => {
      const slice = staticBytes.subarray(spec.offset, spec.offset + spec.byteLength);
      const size = alignUp(slice.byteLength, STORAGE_ALIGNMENT_BYTES);
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `enc-stem-bin-${label}`,
        size,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, slice, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    };

    this.stemBuffers = {
      conv1W: makeBuf('conv1-w', stemSpecs.conv1W),
      conv1B: makeBuf('conv1-b', stemSpecs.conv1B),
      conv2W: makeBuf('conv2-w', stemSpecs.conv2W),
      conv2B: makeBuf('conv2-b', stemSpecs.conv2B),
      encPos: makeBuf('enc-pos', stemSpecs.encPos),
      lnPostW: makeBuf('ln-post-w', stemSpecs.lnPostW),
      lnPostB: makeBuf('ln-post-b', stemSpecs.lnPostB),
    };

    this.dummyBiasBuf = this.gpuCtx.createTrackedBuffer({
      label: 'enc-dummy-bias',
      size: alignUp(Math.max(this.cfg.dModel, this.cfg.dFfn) * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  /**
   * Direct binary upload of pre-packed resident layers (Uint8Array[]) from `encoder_layers.wgpu.bin`.
   */
  uploadResidentBinaryLayers(layerBinaryBlobs) {
    const queue = this.gpuCtx.device.queue;
    this.residentLayerBuffers = layerBinaryBlobs.map((bin, idx) => {
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `enc-resident-bin-layer-${idx}`,
        size: bin.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, bin, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    });
  }

  /**
   * Resident upload (Whisper Small / micro control): loads all encoder layers into VRAM once.
   */
  uploadResidentLayers(encoderLayersFloatMaps) {
    const queue = this.gpuCtx.device.queue;
    this.residentLayerBuffers = encoderLayersFloatMaps.map((layerMap, idx) => {
      const bin = packLayerWeightsToBinary(this.layerLayout, layerMap);
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `enc-resident-layer-${idx}`,
        size: bin.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, bin, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    });
  }

  _writeUniform(u32OrF32Values) {
    const slot = this.uniformSlotIndex;
    this.uniformSlotIndex = (this.uniformSlotIndex + 1) % 2048;
    const byteOffset = slot * STORAGE_ALIGNMENT_BYTES;
    const raw = new ArrayBuffer(64);
    const dv = new DataView(raw);
    for (let i = 0; i < u32OrF32Values.length; i++) {
      const entry = u32OrF32Values[i];
      if (typeof entry === 'object' && entry.f32 !== undefined) {
        dv.setFloat32(i * 4, entry.f32, true);
      } else {
        dv.setUint32(i * 4, entry >>> 0, true);
      }
    }
    this.gpuCtx.device.queue.writeBuffer(this.pool.get('UNIFORM_RING'), byteOffset, raw);
    return { buffer: this.pool.get('UNIFORM_RING'), offset: byteOffset, size: 64 };
  }

  _sliceLayerTensor(layerBuf, name) {
    const spec = this.layerLayout.tensors[name];
    if (!spec) throw new Error(`Encoder layer tensor "${name}" not found in layout`);
    return { buffer: layerBuf, offset: spec.offset, size: spec.byteLength };
  }

  _encodeDequantIfNeeded(encoder, layerBuf, weightName, scratchElemOffset = 0) {
    if (this.runtimeOpts.weightQuant === 'fp16') {
      return {
        buffer: layerBuf,
        offset: this.layerLayout.tensors[`${weightName}.weight`].offset,
        size: this.layerLayout.tensors[`${weightName}.weight`].byteLength,
        elemOffset: 0,
      };
    }

    const qsSpec = this.layerLayout.tensors[`${weightName}.qs`];
    const scSpec = this.layerLayout.tensors[`${weightName}.scales`];
    const [rows, cols] = qsSpec.shape;
    const numGroups = (rows * cols) / 32;

    const dequantPipe = this.runtimeOpts.weightQuant === 'q8_0'
      ? this.pipelines.q8_dequant
      : this.pipelines.q4_dequant;

    const uBuf = this._writeUniform([numGroups, 0, 0, scratchElemOffset]);
    const bg = this.gpuCtx.device.createBindGroup({
      layout: dequantPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: { buffer: layerBuf, offset: qsSpec.offset, size: qsSpec.byteLength } },
        { binding: 2, resource: { buffer: layerBuf, offset: scSpec.offset, size: scSpec.byteLength } },
        { binding: 3, resource: { buffer: this.pool.get('W_FP16_SCRATCH') } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(dequantPipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(numGroups / 64));
    pass.end();

    return {
      buffer: this.pool.get('W_FP16_SCRATCH'),
      offset: 0,
      size: this.pool.get('W_FP16_SCRATCH').size,
      elemOffset: scratchElemOffset,
    };
  }

  _encodeGemm(encoder, { xBuf, wBinding, biasBinding, yBuf, M, N, K, hasBias, applyGelu = false, xOffset = 0, yOffset = 0, wOffset = 0, biasOffset = 0 }) {
    const uBuf = this._writeUniform([
      M, N, K, hasBias ? 1 : 0, applyGelu ? 1 : 0,
      xOffset, wOffset, yOffset, biasOffset, 0, 0, 0,
    ]);
    const bg = this.gpuCtx.device.createBindGroup({
      layout: this.pipelines.gemm_act.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: { buffer: wBinding.buffer, offset: wBinding.offset, size: wBinding.size } },
        { binding: 3, resource: biasBinding ?? { buffer: this.dummyBiasBuf } },
        { binding: 4, resource: { buffer: yBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.gemm_act);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64));
    pass.end();
  }

  _encodeLayerNorm(encoder, { pipe, xBuf, gammaBinding, betaBinding, yBuf, rows, dModel }) {
    const uBuf = this._writeUniform([rows, dModel, { f32: this.cfg.layerNormEps }, 0, 0, 0, 0, 0]);
    const bg = this.gpuCtx.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: { buffer: xBuf } },
        { binding: 2, resource: gammaBinding },
        { binding: 3, resource: betaBinding },
        { binding: 4, resource: { buffer: yBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(rows);
    pass.end();
  }

  _encodeResidualAdd(encoder, hInBuf, deltaBuf, hOutBuf, count) {
    const uBuf = this._writeUniform([count, 0, 0, 0]);
    const bg = this.gpuCtx.device.createBindGroup({
      layout: this.pipelines.residual_add.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: { buffer: hInBuf } },
        { binding: 2, resource: { buffer: deltaBuf } },
        { binding: 3, resource: { buffer: hOutBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.residual_add);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(count / 256));
    pass.end();
  }

  /**
   * Encodes & submits 1 Encoder Transformer block split into short watchdog-safe CommandBuffers:
   *   CB 1: Attention sub-block (LN1 -> Q/K/V -> FlashAttention-2 -> out_proj -> ResidualAdd)
   *   CB 2..N: FFN sub-block (LN2 -> sequence tiles in small batches -> ResidualAdd)
   * Returns number of CommandBuffers submitted for this layer.
   */
  submitSingleEncoderLayer(layerIndex, layerBuf, hInName, hOutName) {
    const device = this.gpuCtx.device;
    const d = this.cfg.dModel;
    const dFfn = this.cfg.dFfn;
    const T = this.cfg.encoderSeqLen;
    let submitted = 0;

    const hIn = this.pool.get(hInName);
    const hOut = this.pool.get(hOutName);
    const lnOut = this.pool.get('LN_OUT');
    const qBuf = this.pool.get('Q');
    const kBuf = this.pool.get('K');
    const vBuf = this.pool.get('V');
    const attnOut = this.pool.get('ATTN_OUT');
    const conv1Out = this.pool.get('CONV1_OUT');
    const ffnTile = this.pool.get('FFN_TILE');

    // === CB 1: Attention Sub-Block ===
    {
      const encoder = device.createCommandEncoder({ label: `enc-layer-${layerIndex}-attn` });

      // 1. Pre-LN 1 -> LN_OUT
      this._encodeLayerNorm(encoder, {
        pipe: this.pipelines.layernorm_enc,
        xBuf: hIn,
        gammaBinding: this._sliceLayerTensor(layerBuf, 'self_attn_layer_norm.weight'),
        betaBinding: this._sliceLayerTensor(layerBuf, 'self_attn_layer_norm.bias'),
        yBuf: lnOut,
        rows: T,
        dModel: d,
      });

      // 2. Q, K (no bias!), V projections
      const wQ = this._encodeDequantIfNeeded(encoder, layerBuf, 'self_attn.q_proj', 0);
      this._encodeGemm(encoder, {
        xBuf: lnOut, wBinding: wQ, biasBinding: this._sliceLayerTensor(layerBuf, 'self_attn.q_proj.bias'),
        yBuf: qBuf, M: T, N: d, K: d, hasBias: true, wOffset: wQ.elemOffset,
      });

      const wK = this._encodeDequantIfNeeded(encoder, layerBuf, 'self_attn.k_proj', 0);
      this._encodeGemm(encoder, {
        xBuf: lnOut, wBinding: wK, biasBinding: null,
        yBuf: kBuf, M: T, N: d, K: d, hasBias: false, wOffset: wK.elemOffset,
      });

      const wV = this._encodeDequantIfNeeded(encoder, layerBuf, 'self_attn.v_proj', 0);
      this._encodeGemm(encoder, {
        xBuf: lnOut, wBinding: wV, biasBinding: this._sliceLayerTensor(layerBuf, 'self_attn.v_proj.bias'),
        yBuf: vBuf, M: T, N: d, K: d, hasBias: true, wOffset: wV.elemOffset,
      });

      // 3. FlashAttention-2 (32x32 or 16x32 register-O_i fallback, double guard for T=1500)
      const attnUniform = this._writeUniform([
        T, T, this.cfg.numHeads, this.cfg.headDim, 0, { f32: 1.0 / Math.sqrt(this.cfg.headDim) }, 0, 0,
      ]);
      const attnBg = device.createBindGroup({
        layout: this.pipelines[this.attnPipeKey].getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: attnUniform },
          { binding: 1, resource: { buffer: qBuf } },
          { binding: 2, resource: { buffer: kBuf } },
          { binding: 3, resource: { buffer: vBuf } },
          { binding: 4, resource: { buffer: attnOut } },
        ],
      });
      const attnPass = encoder.beginComputePass();
      attnPass.setPipeline(this.pipelines[this.attnPipeKey]);
      attnPass.setBindGroup(0, attnBg);
      attnPass.dispatchWorkgroups(Math.ceil(T / this.attnBlockR), this.cfg.numHeads);
      attnPass.end();

      // 4. out_proj -> Q (reused as delta) + ResidualAdd(H_in + delta -> H_out)
      const wO = this._encodeDequantIfNeeded(encoder, layerBuf, 'self_attn.out_proj', 0);
      this._encodeGemm(encoder, {
        xBuf: attnOut, wBinding: wO, biasBinding: this._sliceLayerTensor(layerBuf, 'self_attn.out_proj.bias'),
        yBuf: qBuf, M: T, N: d, K: d, hasBias: true, wOffset: wO.elemOffset,
      });
      this._encodeResidualAdd(encoder, hIn, qBuf, hOut, T * d);

      // 5. Pre-LN 2 -> LN_OUT (ready for FFN tiles)
      this._encodeLayerNorm(encoder, {
        pipe: this.pipelines.layernorm_enc,
        xBuf: hOut,
        gammaBinding: this._sliceLayerTensor(layerBuf, 'final_layer_norm.weight'),
        betaBinding: this._sliceLayerTensor(layerBuf, 'final_layer_norm.bias'),
        yBuf: lnOut,
        rows: T,
        dModel: d,
      });

      device.queue.submit([encoder.finish()]);
      submitted += 1;
    }

    // === CB 2: FFN fc1 + GELU (EXACTLY 1x dequant of fc1 per layer!) ===
    // First half [0 .. halfT) written to idle CONV1_OUT; second half [halfT .. T) to FFN_TILE.
    const halfT = Math.floor(T / 2);
    const secondT = T - halfT;
    {
      const encoder = device.createCommandEncoder({ label: `enc-layer-${layerIndex}-fc1` });
      const w1 = this._encodeDequantIfNeeded(encoder, layerBuf, 'fc1', 0);
      const fc1Bias = this._sliceLayerTensor(layerBuf, 'fc1.bias');
      if (halfT > 0) {
        this._encodeGemm(encoder, {
          xBuf: lnOut, wBinding: w1, biasBinding: fc1Bias,
          yBuf: conv1Out, M: halfT, N: dFfn, K: d, hasBias: true, applyGelu: true,
          xOffset: 0, yOffset: 0, wOffset: w1.elemOffset,
        });
      }
      if (secondT > 0) {
        this._encodeGemm(encoder, {
          xBuf: lnOut, wBinding: w1, biasBinding: fc1Bias,
          yBuf: ffnTile, M: secondT, N: dFfn, K: d, hasBias: true, applyGelu: true,
          xOffset: halfT * d, yOffset: 0, wOffset: w1.elemOffset,
        });
      }
      device.queue.submit([encoder.finish()]);
      submitted += 1;
    }

    // === CB 3: FFN fc2 + ResidualAdd (EXACTLY 1x dequant of fc2 per layer!) ===
    {
      const encoder = device.createCommandEncoder({ label: `enc-layer-${layerIndex}-fc2` });
      const w2 = this._encodeDequantIfNeeded(encoder, layerBuf, 'fc2', 0);
      const fc2Bias = this._sliceLayerTensor(layerBuf, 'fc2.bias');
      if (halfT > 0) {
        this._encodeGemm(encoder, {
          xBuf: conv1Out, wBinding: w2, biasBinding: fc2Bias,
          yBuf: qBuf, M: halfT, N: d, K: dFfn, hasBias: true, applyGelu: false,
          xOffset: 0, yOffset: 0, wOffset: w2.elemOffset,
        });
      }
      if (secondT > 0) {
        this._encodeGemm(encoder, {
          xBuf: ffnTile, wBinding: w2, biasBinding: fc2Bias,
          yBuf: qBuf, M: secondT, N: d, K: dFfn, hasBias: true, applyGelu: false,
          xOffset: 0, yOffset: halfT * d, wOffset: w2.elemOffset,
        });
      }
      this._encodeResidualAdd(encoder, hOut, qBuf, hIn, T * d);
      device.queue.submit([encoder.finish()]);
      submitted += 1;
    }

    return submitted;
  }

  /**
   * Runs the complete Encoder: Conv1D stem -> AddPos -> L_enc layers (resident or OPFS 2-slot) -> ln_post.
   * Returns a GPUBuffer containing FP32 encoder_hidden_states [T_enc, dModel] + execution telemetry.
   */
  async run(melFloat32, { layerStore = null, onLayerTrace = null, onProgress = null, drainEachLayer = false, shouldStop = null, waitWhilePaused = null } = {}) {
    await this.compilePipelines();
    const device = this.gpuCtx.device;
    const useF16 = this.gpuCtx.useF16;
    const d = this.cfg.dModel;
    const T = this.cfg.encoderSeqLen;
    const tIn = this.cfg.encoderInputFrames;

    // Upload Log-Mel input
    const melTyped = packActArray(melFloat32, useF16);
    writeBufferChunked(device.queue, this.pool.get('MEL_IN'), melTyped, 0, this.runtimeOpts.uploadChunkBytes);

    // Stem CommandBuffer: Conv1 (s=1) -> Conv2 (s=2, transpose) -> AddPos -> H_A
    const stemEnc = device.createCommandEncoder({ label: 'enc-stem' });
    {
      const u1 = this._writeUniform([this.cfg.nMels, tIn, d, tIn, 1, 0, 0, 0]);
      const bg1 = device.createBindGroup({
        layout: this.pipelines.conv1d_gelu.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u1 },
          { binding: 1, resource: { buffer: this.pool.get('MEL_IN') } },
          { binding: 2, resource: { buffer: this.stemBuffers.conv1W } },
          { binding: 3, resource: { buffer: this.stemBuffers.conv1B } },
          { binding: 4, resource: { buffer: this.pool.get('CONV1_OUT') } },
        ],
      });
      const p1 = stemEnc.beginComputePass();
      p1.setPipeline(this.pipelines.conv1d_gelu);
      p1.setBindGroup(0, bg1);
      p1.dispatchWorkgroups(Math.ceil(tIn / 16), Math.ceil(d / 16));
      p1.end();

      const u2 = this._writeUniform([d, tIn, d, T, 2, 1, 0, 0]);
      const bg2 = device.createBindGroup({
        layout: this.pipelines.conv1d_gelu.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u2 },
          { binding: 1, resource: { buffer: this.pool.get('CONV1_OUT') } },
          { binding: 2, resource: { buffer: this.stemBuffers.conv2W } },
          { binding: 3, resource: { buffer: this.stemBuffers.conv2B } },
          { binding: 4, resource: { buffer: this.pool.get('LN_OUT') } },
        ],
      });
      const p2 = stemEnc.beginComputePass();
      p2.setPipeline(this.pipelines.conv1d_gelu);
      p2.setBindGroup(0, bg2);
      p2.dispatchWorkgroups(Math.ceil(T / 16), Math.ceil(d / 16));
      p2.end();

      const uPos = this._writeUniform([T * d, 0, 0, 0]);
      const bgPos = device.createBindGroup({
        layout: this.pipelines.add_pos.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: uPos },
          { binding: 1, resource: { buffer: this.pool.get('LN_OUT') } },
          { binding: 2, resource: { buffer: this.stemBuffers.encPos } },
          { binding: 3, resource: { buffer: this.pool.get('H_A') } },
        ],
      });
      const p3 = stemEnc.beginComputePass();
      p3.setPipeline(this.pipelines.add_pos);
      p3.setBindGroup(0, bgPos);
      p3.dispatchWorkgroups(Math.ceil((T * d) / 256));
      p3.end();
    }
    device.queue.submit([stemEnc.finish()]);
    if (drainEachLayer) await device.queue.onSubmittedWorkDone();

    let commandBuffersSubmitted = 1; // stem
    let chunksUploaded = 0;

    // Each layer reads H_A -> writes intermediate H_B -> writes final H_A (so H_A always holds latest H_k!)
    if (this.runtimeOpts.streamingMode === 'opfs-2slot') {
      if (!layerStore) throw new Error('opfs-2slot streaming mode requires a layerStore');
      const stats = await runDoubleBufferedLayerPipeline({
        layerCount: this.cfg.encoderLayers,
        layerStore,
        slots: [this.pool.get('ENC_SLOT_A'), this.pool.get('ENC_SLOT_B')],
        queue: device.queue,
        uploadChunkBytes: this.runtimeOpts.uploadChunkBytes,
        executeLayer: async (k, slotBuf) => {
          if (waitWhilePaused) await waitWhilePaused();
          if (shouldStop && shouldStop()) throw new DOMException('Transcription stopped by user', 'AbortError');
          if (this.gpuCtx.deviceLostCount > 0) throw new Error(`WebGPU device lost before Encoder layer ${k}`);
          const tL0 = performance.now();
          commandBuffersSubmitted += this.submitSingleEncoderLayer(k, slotBuf, 'H_A', 'H_B');
          if (drainEachLayer) {
            await device.queue.onSubmittedWorkDone();
            if (onProgress) onProgress(`  encoder: layer ${k + 1}/${this.cfg.encoderLayers} (${Math.round(performance.now() - tL0)} ms)`);
          }
        },
        onTrace: onLayerTrace,
      });
      chunksUploaded = stats.totalChunksUploaded;
    } else {
      if (!this.residentLayerBuffers) throw new Error('Resident encoder layers not uploaded');
      for (let k = 0; k < this.cfg.encoderLayers; k++) {
        if (waitWhilePaused) await waitWhilePaused();
        if (shouldStop && shouldStop()) throw new DOMException('Transcription stopped by user', 'AbortError');
        if (this.gpuCtx.deviceLostCount > 0) throw new Error(`WebGPU device lost before Encoder layer ${k}`);
        const tL0 = performance.now();
        commandBuffersSubmitted += this.submitSingleEncoderLayer(k, this.residentLayerBuffers[k], 'H_A', 'H_B');
        if (drainEachLayer) {
          await device.queue.onSubmittedWorkDone();
          if (onProgress) onProgress(`  encoder: layer ${k + 1}/${this.cfg.encoderLayers} (${Math.round(performance.now() - tL0)} ms)`);
        }
      }
    }
    if (this.gpuCtx.deviceLostCount > 0) throw new Error('WebGPU device lost during Encoder');

    // Final ln_post -> FP32 output buffer (stored in H_B if H is fp32, or dedicated output buffer)
    const encHiddenOut = this.gpuCtx.createTrackedBuffer({
      label: 'enc-hidden-output-f32',
      size: alignUp(T * d * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const postEnc = device.createCommandEncoder({ label: 'enc-ln-post' });
    this._encodeLayerNorm(postEnc, {
      pipe: this.pipelines.layernorm_post,
      xBuf: this.pool.get('H_A'),
      gammaBinding: { buffer: this.stemBuffers.lnPostW },
      betaBinding: { buffer: this.stemBuffers.lnPostB },
      yBuf: encHiddenOut,
      rows: T,
      dModel: d,
    });
    device.queue.submit([postEnc.finish()]);
    commandBuffersSubmitted += 1;
    await device.queue.onSubmittedWorkDone();

    return {
      hiddenStatesBuffer: encHiddenOut,
      commandBuffersSubmitted,
      chunksUploaded,
      streamingMode: this.runtimeOpts.streamingMode,
      attentionProfile: this.gpuCtx.diagnostics?.selectedAttentionProfile ?? '16x32',
    };
  }
}
