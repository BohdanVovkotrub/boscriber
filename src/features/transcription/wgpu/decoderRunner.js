/**
 * Whisper WebGPU Decoder Runner (Stage 21.3 / 21.5).
 *
 * Implements:
 * - Lazy compilation of Decoder WGSL pipelines (Errata C5: not compiled during Encoder startup).
 * - One-time Cross-KV precomputation from encoder_hidden_states.
 * - Single-pass lang=auto detection at pos=0:
 *     * Computes ONLY the 99 (Small) / 100 (Turbo incl. <|yue|>) language rows at rowOffset=langStart.
 *     * Bypasses static suppression mask (skipStaticMask=true).
 *     * Reads back 4 * numLanguages bytes (~400 B).
 * - Skips lm_head completely on pos=1 (language) and pos=2 (transcribe/translate).
 * - Applies begin_suppress_tokens at pos=3, static suppression bitmask + dynamic no_repeat_ngram
 *   bannedIds + mandatory idx < V guard on all text generation steps, with 8-byte GPU argmax readback.
 * - EOT termination & streaming UTF-8 token emission via WhisperTokenizer.
 */

import {
  buildEmbedLookupQ4Shader,
  buildEmbedLookupQ8Shader,
  buildFlashAttentionShader,
  buildGeluShader,
  buildGemmShader,
  buildKvCacheAppendShader,
  buildLayerNormShader,
  buildLogitMaskArgmaxShader,
  buildMatvecQ4Shader,
  buildMatvecQ8Shader,
  buildQ4DequantShader,
  buildQ8DequantShader,
  buildResidualAddShader,
} from './shaders.js';
import {
  alignUp,
  computeDecoderLayerLayout,
  computeEmbeddingLayout,
  packFloat32ToFloat16Array,
  packLayerWeightsToBinary,
} from './weightLayout.js';
import { writeBufferChunked } from './bufferManager.js';
import { buildStaticSuppressionBitmask, computeNoRepeatNgramBannedIds } from './tokenizer.js';
import { STORAGE_ALIGNMENT_BYTES } from './modelConfig.js';

function packActArray(f32, useF16) {
  return useF16 ? packFloat32ToFloat16Array(f32) : new Float32Array(f32);
}

export class WhisperDecoderRunner {
  constructor(gpuCtx, pool, cfg, runtimeOpts) {
    this.gpuCtx = gpuCtx;
    this.pool = pool;
    this.cfg = cfg;
    this.runtimeOpts = runtimeOpts;
    this.decoderQuant = runtimeOpts.decoderQuant ?? 'q4_0';
    this.layerLayout = computeDecoderLayerLayout(cfg, this.decoderQuant);
    this.embeddingQuant = runtimeOpts.embeddingQuant ?? 'q4_0';
    this.embedLayout = computeEmbeddingLayout(cfg, this.embeddingQuant);
    this.pipelines = null;
    this.layerBuffers = null;
    this.embedBuffer = null;
    this.decPosBuffer = null;
    this.decLnW = null;
    this.decLnB = null;
    this.staticMaskBuf = null;
    this.bannedIdsBuf = null;
    this.dummyBiasBuf = null;
    this.uniformSlotIndex = 0;
  }

  async compilePipelines() {
    if (this.pipelines) return this.pipelines;
    const useF16 = this.gpuCtx.useF16;
    const isQ8Emb = this.embeddingQuant === 'q8_0';
    const isQ8Dec = this.decoderQuant === 'q8_0';
    const buildLayerMatvec = isQ8Dec ? buildMatvecQ8Shader : buildMatvecQ4Shader;
    const entries = [
      ['dec_embed', isQ8Emb ? buildEmbedLookupQ8Shader({ useF16 }) : buildEmbedLookupQ4Shader({ useF16 })],
      ['dec_ln_f32', buildLayerNormShader({ useF16, hPrecision: 'fp32', outPrecision: 'fp32' })],
      ['dec_matvec_q4', buildLayerMatvec({ useF16, inPrecision: 'fp32', outPrecision: 'fp32' })],
      ['dec_matvec_lmhead', isQ8Emb ? buildMatvecQ8Shader({ useF16, inPrecision: 'fp32', outPrecision: 'fp32' }) : buildMatvecQ4Shader({ useF16, inPrecision: 'fp32', outPrecision: 'fp32' })],
      ['dec_matvec_q4_to_act', buildLayerMatvec({ useF16, inPrecision: 'fp32', outPrecision: 'act' })],
      ['dec_matvec_q4_from_act', buildLayerMatvec({ useF16, inPrecision: 'act', outPrecision: 'fp32' })],
      ['dec_q4_dequant_act', isQ8Dec ? buildQ8DequantShader({ useF16 }) : buildQ4DequantShader({ useF16 })],
      ['dec_gemm_cross_kv', buildGemmShader({ useF16, inPrecision: 'fp32', outPrecision: 'act' })],
      ['dec_gelu_f32', buildGeluShader({ useF16: false, inPlace: true })],
      ['dec_res_add_f32', buildResidualAddShader({ useF16: false, hPrecision: 'fp32', deltaPrecision: 'fp32' })],
      ['dec_kv_append', buildKvCacheAppendShader({ useF16, inPrecision: 'fp32' })],
      ['dec_attn_16x32', buildFlashAttentionShader({ useF16, profile: '16x32' })],
      ['dec_logit_argmax', buildLogitMaskArgmaxShader()],
    ];
    const compiled = {};
    for (const [key, code] of entries) {
      compiled[key] = await this.gpuCtx.getOrCompilePipeline(`${key}_${this.decoderQuant}_${this.embeddingQuant}`, code);
    }
    this.pipelines = compiled;
    return compiled;
  }

  /**
   * Direct binary upload of pre-packed Decoder weights from `static.wgpu.bin` + HF suppress_tokens.
   */
  uploadPackedBinary(staticBytes, manifest) {
    this.decoderQuant = manifest.decoderQuant ?? 'q4_0';
    this.layerLayout = computeDecoderLayerLayout(this.cfg, this.decoderQuant);
    this.embeddingQuant = manifest.embeddingQuant ?? 'q4_0';
    this.embedLayout = computeEmbeddingLayout(this.cfg, this.embeddingQuant);
    this.pipelines = null;
    const queue = this.gpuCtx.device.queue;
    const makeSliceBuf = (label, spec) => {
      const slice = staticBytes.subarray(spec.offset, spec.offset + spec.byteLength);
      const buf = this.gpuCtx.createTrackedBuffer({
        label,
        size: alignUp(slice.byteLength, STORAGE_ALIGNMENT_BYTES),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, slice, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    };

    this.layerBuffers = manifest.decoderLayers.map((spec, idx) => makeSliceBuf(`dec-bin-layer-${idx}`, spec));
    this.embedBuffer = makeSliceBuf('dec-bin-embed-q4', manifest.embedTokens);
    this.decPosBuffer = makeSliceBuf('dec-bin-pos', manifest.decoderCommon.decPos);
    this.decLnW = makeSliceBuf('dec-bin-ln-w', manifest.decoderCommon.decLnW);
    this.decLnB = makeSliceBuf('dec-bin-ln-b', manifest.decoderCommon.decLnB);

    const extraSuppress = Array.isArray(manifest.suppressTokens) ? manifest.suppressTokens : [];
    const maskWords = buildStaticSuppressionBitmask(this.cfg, extraSuppress);
    this.staticMaskBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-static-mask',
      size: alignUp(maskWords.byteLength, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    writeBufferChunked(queue, this.staticMaskBuf, maskWords, 0);

    this.bannedIdsBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-banned-ids',
      size: alignUp(64 * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.dummyBiasBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-dummy-bias',
      size: alignUp(Math.max(this.cfg.dModel, this.cfg.dFfn, 256) * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const d = this.cfg.dModel;
    const T = this.cfg.encoderSeqLen;
    const TMax = this.cfg.maxDecoderTokens;
    const L = this.cfg.decoderLayers;
    const kvBytes = this.gpuCtx.useF16 ? 2 : 4;
    this.crossKBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-cross-k-f16',
      size: alignUp(L * T * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.crossVBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-cross-v-f16',
      size: alignUp(L * T * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.selfKBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-self-k-f16',
      size: alignUp(L * TMax * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.selfVBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-self-v-f16',
      size: alignUp(L * TMax * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  uploadWeights(decoderLayersFloatMaps, decoderCommon) {
    const queue = this.gpuCtx.device.queue;
    const useF16 = this.gpuCtx.useF16;

    this.layerBuffers = decoderLayersFloatMaps.map((layerMap, idx) => {
      const bin = packLayerWeightsToBinary(this.layerLayout, layerMap);
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `dec-layer-${idx}`,
        size: bin.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, bin, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    });

    const embBin = packLayerWeightsToBinary(this.embedLayout, {
      embed_tokens: decoderCommon.embed_tokens,
    });
    this.embedBuffer = this.gpuCtx.createTrackedBuffer({
      label: 'dec-tied-embed-q4',
      size: embBin.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    writeBufferChunked(queue, this.embedBuffer, embBin, 0, this.runtimeOpts.uploadChunkBytes);

    const makeActBuf = (label, f32) => {
      const typed = packActArray(f32, useF16);
      const buf = this.gpuCtx.createTrackedBuffer({
        label,
        size: alignUp(typed.byteLength, STORAGE_ALIGNMENT_BYTES),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      writeBufferChunked(queue, buf, typed, 0, this.runtimeOpts.uploadChunkBytes);
      return buf;
    };

    this.decPosBuffer = makeActBuf('dec-pos', decoderCommon.embed_positions);
    this.decLnW = makeActBuf('dec-ln-w', decoderCommon['layer_norm.weight']);
    this.decLnB = makeActBuf('dec-ln-b', decoderCommon['layer_norm.bias']);

    const maskWords = buildStaticSuppressionBitmask(this.cfg);
    this.staticMaskBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-static-mask',
      size: alignUp(maskWords.byteLength, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    writeBufferChunked(queue, this.staticMaskBuf, maskWords, 0);

    this.bannedIdsBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-banned-ids',
      size: alignUp(64 * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    this.dummyBiasBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-dummy-bias',
      size: alignUp(Math.max(this.cfg.dModel, this.cfg.dFfn, 256) * 4, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // FP16 KV caches when shader-f16 is active (saves 38 MiB Turbo / 68.5 MiB Small!)
    const d = this.cfg.dModel;
    const T = this.cfg.encoderSeqLen;
    const TMax = this.cfg.maxDecoderTokens;
    const L = this.cfg.decoderLayers;
    const kvBytes = this.gpuCtx.useF16 ? 2 : 4;
    this.crossKBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-cross-k-f16',
      size: alignUp(L * T * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.crossVBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-cross-v-f16',
      size: alignUp(L * T * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.selfKBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-self-k-f16',
      size: alignUp(L * TMax * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.selfVBuf = this.gpuCtx.createTrackedBuffer({
      label: 'dec-self-v-f16',
      size: alignUp(L * TMax * d * kvBytes, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  _writeUniform(values) {
    const slot = this.uniformSlotIndex;
    this.uniformSlotIndex = (this.uniformSlotIndex + 1) % 2048;
    const byteOffset = slot * STORAGE_ALIGNMENT_BYTES;
    const raw = new ArrayBuffer(64);
    const dv = new DataView(raw);
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (typeof v === 'object' && v.f32 !== undefined) {
        dv.setFloat32(i * 4, v.f32, true);
      } else {
        dv.setUint32(i * 4, v >>> 0, true);
      }
    }
    this.gpuCtx.device.queue.writeBuffer(this.pool.get('UNIFORM_RING'), byteOffset, raw);
    return { buffer: this.pool.get('UNIFORM_RING'), offset: byteOffset, size: 64 };
  }

  _sliceLayer(layerBuf, name) {
    const spec = this.layerLayout.tensors[name];
    return { buffer: layerBuf, offset: spec.offset, size: spec.byteLength };
  }

  _encodeMatvecQ4(encoder, { pipe = null, xBuf, xOffsetBytes = 0, xSizeBytes = null, weightBuf, qsSpec, scSpec, biasBinding, yBuf, numRows, K, rowOffset = 0, hasBias = true, yOffset = 0 }) {
    const activePipe = pipe ?? this.pipelines.dec_matvec_q4;
    const uBuf = this._writeUniform([numRows, K, rowOffset, hasBias ? 1 : 0, 0, 0, 0, yOffset]);
    const bg = this.gpuCtx.device.createBindGroup({
      layout: activePipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: xSizeBytes ? { buffer: xBuf, offset: xOffsetBytes, size: xSizeBytes } : { buffer: xBuf } },
        { binding: 2, resource: { buffer: weightBuf, offset: qsSpec.offset, size: qsSpec.byteLength } },
        { binding: 3, resource: { buffer: weightBuf, offset: scSpec.offset, size: scSpec.byteLength } },
        { binding: 4, resource: biasBinding ?? { buffer: this.dummyBiasBuf } },
        { binding: 5, resource: { buffer: yBuf } },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(activePipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(numRows);
    pass.end();
  }

  /**
   * Precomputes FP16 Cross-Attention K & V once for all decoder layers using the fast
   * 64x64x32 register-tiled GEMM and reusing pool.get('W_FP16_SCRATCH') (0 extra scratch VRAM!).
   */
  async precomputeCrossKV(encoderHiddenStatesBuf, onProgress = null) {
    await this.compilePipelines();
    const device = this.gpuCtx.device;
    const d = this.cfg.dModel;
    const T = this.cfg.encoderSeqLen;
    const L = this.cfg.decoderLayers;
    const numGroups = (d * d) / 32;
    const wScratch = this.pool.get('W_FP16_SCRATCH');

    for (let l = 0; l < L; l++) {
      const layerBuf = this.layerBuffers[l];
      const ckQs = this.layerLayout.tensors['encoder_attn.k_proj.qs'];
      const ckSc = this.layerLayout.tensors['encoder_attn.k_proj.scales'];
      const cvQs = this.layerLayout.tensors['encoder_attn.v_proj.qs'];
      const cvSc = this.layerLayout.tensors['encoder_attn.v_proj.scales'];
      const cvBias = this._sliceLayer(layerBuf, 'encoder_attn.v_proj.bias');
      const dstElemOffset = l * T * d;

      const enc = device.createCommandEncoder({ label: `dec-cross-kv-l${l}` });

      // 1. Dequant K (FP16) -> W_FP16_SCRATCH + 64x64x32 GEMM -> crossKBuf (FP16, bias=False)
      {
        const uD = this._writeUniform([numGroups, 0, 0, 0]);
        const bgD = device.createBindGroup({
          layout: this.pipelines.dec_q4_dequant_act.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uD },
            { binding: 1, resource: { buffer: layerBuf, offset: ckQs.offset, size: ckQs.byteLength } },
            { binding: 2, resource: { buffer: layerBuf, offset: ckSc.offset, size: ckSc.byteLength } },
            { binding: 3, resource: { buffer: wScratch } },
          ],
        });
        const pD = enc.beginComputePass();
        pD.setPipeline(this.pipelines.dec_q4_dequant_act);
        pD.setBindGroup(0, bgD);
        pD.dispatchWorkgroups(Math.ceil(numGroups / 64));
        pD.end();

        const uG = this._writeUniform([T, d, d, 0, 0, 0, 0, dstElemOffset, 0, 0, 0, 0]);
        const bgG = device.createBindGroup({
          layout: this.pipelines.dec_gemm_cross_kv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uG },
            { binding: 1, resource: { buffer: encoderHiddenStatesBuf } },
            { binding: 2, resource: { buffer: wScratch } },
            { binding: 3, resource: { buffer: this.dummyBiasBuf } },
            { binding: 4, resource: { buffer: this.crossKBuf } },
          ],
        });
        const pG = enc.beginComputePass();
        pG.setPipeline(this.pipelines.dec_gemm_cross_kv);
        pG.setBindGroup(0, bgG);
        pG.dispatchWorkgroups(Math.ceil(d / 64), Math.ceil(T / 64));
        pG.end();
      }

      // 2. Dequant V (FP16) -> W_FP16_SCRATCH + 64x64x32 GEMM (+ fused FP16 bias!) -> crossVBuf (FP16)
      {
        const uD = this._writeUniform([numGroups, 0, 0, 0]);
        const bgD = device.createBindGroup({
          layout: this.pipelines.dec_q4_dequant_act.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uD },
            { binding: 1, resource: { buffer: layerBuf, offset: cvQs.offset, size: cvQs.byteLength } },
            { binding: 2, resource: { buffer: layerBuf, offset: cvSc.offset, size: cvSc.byteLength } },
            { binding: 3, resource: { buffer: wScratch } },
          ],
        });
        const pD = enc.beginComputePass();
        pD.setPipeline(this.pipelines.dec_q4_dequant_act);
        pD.setBindGroup(0, bgD);
        pD.dispatchWorkgroups(Math.ceil(numGroups / 64));
        pD.end();

        const uG = this._writeUniform([T, d, d, 1, 0, 0, 0, dstElemOffset, 0, 0, 0, 0]);
        const bgG = device.createBindGroup({
          layout: this.pipelines.dec_gemm_cross_kv.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uG },
            { binding: 1, resource: { buffer: encoderHiddenStatesBuf } },
            { binding: 2, resource: { buffer: wScratch } },
            { binding: 3, resource: cvBias },
            { binding: 4, resource: { buffer: this.crossVBuf } },
          ],
        });
        const pG = enc.beginComputePass();
        pG.setPipeline(this.pipelines.dec_gemm_cross_kv);
        pG.setBindGroup(0, bgG);
        pG.dispatchWorkgroups(Math.ceil(d / 64), Math.ceil(T / 64));
        pG.end();
      }

      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      if (onProgress && ((l + 1) % 4 === 0 || l === L - 1)) {
        onProgress(`  decoder: Cross-KV layer ${l + 1}/${L}`);
      }
    }
  }

  async _forwardOneTokenToNormH(tokenId, pos) {
    const device = this.gpuCtx.device;
    const d = this.cfg.dModel;
    const dFfn = this.cfg.dFfn;
    const T = this.cfg.encoderSeqLen;
    const TMax = this.cfg.maxDecoderTokens;
    const L = this.cfg.decoderLayers;

    let hCur = this.pool.get('DEC_H_A');
    let hAlt = this.pool.get('DEC_H_B');
    const decLn = this.pool.get('DEC_LN_OUT');
    const decQkv = this.pool.get('DEC_QKV');
    const decAttnOut = this.pool.get('DEC_ATTN_OUT');
    const decFfn = this.pool.get('DEC_FFN');

    const enc = device.createCommandEncoder({ label: `dec-step-p${pos}` });

    // 1. Embed lookup (tied Q4_0 or Q8_0 W_E) + dec_pos[pos] -> hCur
    {
      const qsSpec = this.embedLayout.tensors['embed_tokens.qs'];
      const scSpec = this.embedLayout.tensors['embed_tokens.scales'];
      const u = this._writeUniform([tokenId, pos, d, 0]);
      const bg = device.createBindGroup({
        layout: this.pipelines.dec_embed.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: this.embedBuffer, offset: qsSpec.offset, size: qsSpec.byteLength } },
          { binding: 2, resource: { buffer: this.embedBuffer, offset: scSpec.offset, size: scSpec.byteLength } },
          { binding: 3, resource: { buffer: this.decPosBuffer } },
          { binding: 4, resource: { buffer: hCur } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.dec_embed);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil((d / 32) / 64));
      pass.end();
    }

    const runLn = (xBuf, gBind, bBind, yBuf) => {
      const u = this._writeUniform([1, d, { f32: this.cfg.layerNormEps }, 0, 0, 0, 0, 0]);
      const bg = device.createBindGroup({
        layout: this.pipelines.dec_ln_f32.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: xBuf } },
          { binding: 2, resource: gBind },
          { binding: 3, resource: bBind },
          { binding: 4, resource: { buffer: yBuf } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.dec_ln_f32);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1);
      pass.end();
    };

    // Ping-pong residual add (hCur + delta -> hAlt, then swap hCur <-> hAlt; zero aliasing!)
    const runResAddSwap = (deltaBuf) => {
      const u = this._writeUniform([d, 0, 0, 0]);
      const bg = device.createBindGroup({
        layout: this.pipelines.dec_res_add_f32.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: hCur } },
          { binding: 2, resource: { buffer: deltaBuf } },
          { binding: 3, resource: { buffer: hAlt } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.dec_res_add_f32);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(d / 256));
      pass.end();
      const tmp = hCur;
      hCur = hAlt;
      hAlt = tmp;
    };

    const runAttn = (qBuf, kBuf, vBuf, seqLenKV, kvOffsetElems) => {
      const u = this._writeUniform([
        1, seqLenKV, this.cfg.numHeads, this.cfg.headDim, 0,
        { f32: 1.0 / Math.sqrt(this.cfg.headDim) }, kvOffsetElems, kvOffsetElems,
      ]);
      const bg = device.createBindGroup({
        layout: this.pipelines.dec_attn_16x32.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: u },
          { binding: 1, resource: { buffer: qBuf } },
          { binding: 2, resource: { buffer: kBuf } },
          { binding: 3, resource: { buffer: vBuf } },
          { binding: 4, resource: { buffer: decAttnOut } },
        ],
      });
      const pass = enc.beginComputePass();
      pass.setPipeline(this.pipelines.dec_attn_16x32);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1, this.cfg.numHeads);
      pass.end();
    };

    for (let l = 0; l < L; l++) {
      const lb = this.layerBuffers[l];
      const t = this.layerLayout.tensors;
      const selfCacheOff = (l * TMax + pos) * d;
      const selfLayerBase = l * TMax * d;
      const crossLayerBase = l * T * d;

      // Self-attention (FP16 Q, K, V, Out for 2x lower KV-cache VRAM & DRAM traffic)
      runLn(hCur, this._sliceLayer(lb, 'self_attn_layer_norm.weight'), this._sliceLayer(lb, 'self_attn_layer_norm.bias'), decLn);
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_to_act,
        xBuf: decLn, weightBuf: lb, qsSpec: t['self_attn.q_proj.qs'], scSpec: t['self_attn.q_proj.scales'],
        biasBinding: this._sliceLayer(lb, 'self_attn.q_proj.bias'), yBuf: decQkv, numRows: d, K: d, hasBias: true, yOffset: 0,
      });
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_to_act,
        xBuf: decLn, weightBuf: lb, qsSpec: t['self_attn.k_proj.qs'], scSpec: t['self_attn.k_proj.scales'],
        biasBinding: null, yBuf: this.selfKBuf, numRows: d, K: d, hasBias: false, yOffset: selfCacheOff,
      });
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_to_act,
        xBuf: decLn, weightBuf: lb, qsSpec: t['self_attn.v_proj.qs'], scSpec: t['self_attn.v_proj.scales'],
        biasBinding: this._sliceLayer(lb, 'self_attn.v_proj.bias'), yBuf: this.selfVBuf, numRows: d, K: d, hasBias: true, yOffset: selfCacheOff,
      });
      runAttn(decQkv, this.selfKBuf, this.selfVBuf, pos + 1, selfLayerBase);
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_from_act,
        xBuf: decAttnOut, weightBuf: lb, qsSpec: t['self_attn.out_proj.qs'], scSpec: t['self_attn.out_proj.scales'],
        biasBinding: this._sliceLayer(lb, 'self_attn.out_proj.bias'), yBuf: decQkv, numRows: d, K: d, hasBias: true, yOffset: 0,
      });
      runResAddSwap(decQkv);

      // Cross-attention (FP16 Q, Cross-KV, Out)
      runLn(hCur, this._sliceLayer(lb, 'encoder_attn_layer_norm.weight'), this._sliceLayer(lb, 'encoder_attn_layer_norm.bias'), decLn);
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_to_act,
        xBuf: decLn, weightBuf: lb, qsSpec: t['encoder_attn.q_proj.qs'], scSpec: t['encoder_attn.q_proj.scales'],
        biasBinding: this._sliceLayer(lb, 'encoder_attn.q_proj.bias'), yBuf: decQkv, numRows: d, K: d, hasBias: true, yOffset: 0,
      });
      runAttn(decQkv, this.crossKBuf, this.crossVBuf, T, crossLayerBase);
      this._encodeMatvecQ4(enc, {
        pipe: this.pipelines.dec_matvec_q4_from_act,
        xBuf: decAttnOut, weightBuf: lb, qsSpec: t['encoder_attn.out_proj.qs'], scSpec: t['encoder_attn.out_proj.scales'],
        biasBinding: this._sliceLayer(lb, 'encoder_attn.out_proj.bias'), yBuf: decQkv, numRows: d, K: d, hasBias: true, yOffset: 0,
      });
      runResAddSwap(decQkv);

      // FFN
      runLn(hCur, this._sliceLayer(lb, 'final_layer_norm.weight'), this._sliceLayer(lb, 'final_layer_norm.bias'), decLn);
      this._encodeMatvecQ4(enc, {
        xBuf: decLn, weightBuf: lb, qsSpec: t['fc1.qs'], scSpec: t['fc1.scales'],
        biasBinding: this._sliceLayer(lb, 'fc1.bias'), yBuf: decFfn, numRows: dFfn, K: d, hasBias: true, yOffset: 0,
      });
      {
        const uG = this._writeUniform([dFfn, 0, 0, 0]);
        const bgG = device.createBindGroup({
          layout: this.pipelines.dec_gelu_f32.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: uG },
            { binding: 1, resource: { buffer: decFfn } },
          ],
        });
        const pG = enc.beginComputePass();
        pG.setPipeline(this.pipelines.dec_gelu_f32);
        pG.setBindGroup(0, bgG);
        pG.dispatchWorkgroups(Math.ceil(dFfn / 256));
        pG.end();
      }
      this._encodeMatvecQ4(enc, {
        xBuf: decFfn, weightBuf: lb, qsSpec: t['fc2.qs'], scSpec: t['fc2.scales'],
        biasBinding: this._sliceLayer(lb, 'fc2.bias'), yBuf: decQkv, numRows: d, K: dFfn, hasBias: true, yOffset: 0,
      });
      runResAddSwap(decQkv);
    }

    // Final decoder LayerNorm -> DEC_LN_OUT
    runLn(hCur, { buffer: this.decLnW }, { buffer: this.decLnB }, decLn);
    device.queue.submit([enc.finish()]);
  }

  async _readbackU32(srcBuf, countU32) {
    const device = this.gpuCtx.device;
    const rb = this.pool.get('READBACK_SMALL');
    const byteLen = countU32 * 4;
    const enc = device.createCommandEncoder({ label: 'dec-readback' });
    enc.copyBufferToBuffer(srcBuf, 0, rb, 0, byteLen);
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ, 0, byteLen);
    const out = new Uint32Array(rb.getMappedRange(0, byteLen).slice(0));
    rb.unmap();
    return out;
  }

  async _detectLanguageAtPos0() {
    const device = this.gpuCtx.device;
    const st = this.cfg.specialTokens;
    const qsSpec = this.embedLayout.tensors['embed_tokens.qs'];
    const scSpec = this.embedLayout.tensors['embed_tokens.scales'];

    // Project ONLY the numLanguages rows [langStart .. langEndExclusive) without static suppression mask!
    const enc = device.createCommandEncoder({ label: 'dec-lang-auto-pos0' });
    this._encodeMatvecQ4(enc, {
      pipe: this.pipelines.dec_matvec_lmhead,
      xBuf: this.pool.get('DEC_LN_OUT'),
      weightBuf: this.embedBuffer,
      qsSpec,
      scSpec,
      biasBinding: null,
      yBuf: this.pool.get('LOGITS'),
      numRows: this.cfg.numLanguages,
      K: this.cfg.dModel,
      rowOffset: st.langStart,
      hasBias: false,
      yOffset: 0,
    });
    device.queue.submit([enc.finish()]);

    // Small ~400 B readback of language logits
    const rawU32 = await this._readbackU32(this.pool.get('LOGITS'), this.cfg.numLanguages);
    const langLogits = new Float32Array(rawU32.buffer);
    let bestOffset = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < langLogits.length; i++) {
      if (langLogits[i] > bestVal) {
        bestVal = langLogits[i];
        bestOffset = i;
      }
    }
    return { tokenId: st.langStart + bestOffset, logit: bestVal };
  }

  async _computeLmHeadAndArgmax({ skipStaticMask = false, bannedIds = [] } = {}) {
    const device = this.gpuCtx.device;
    const qsSpec = this.embedLayout.tensors['embed_tokens.qs'];
    const scSpec = this.embedLayout.tensors['embed_tokens.scales'];

    if (bannedIds.length > 0) {
      const arr = new Uint32Array(Math.min(64, bannedIds.length));
      for (let i = 0; i < arr.length; i++) arr[i] = bannedIds[i];
      device.queue.writeBuffer(this.bannedIdsBuf, 0, arr);
    }

    const enc = device.createCommandEncoder({ label: 'dec-lmhead-argmax' });
    this._encodeMatvecQ4(enc, {
      pipe: this.pipelines.dec_matvec_lmhead,
      xBuf: this.pool.get('DEC_LN_OUT'),
      weightBuf: this.embedBuffer,
      qsSpec,
      scSpec,
      biasBinding: null,
      yBuf: this.pool.get('LOGITS'),
      numRows: this.cfg.vocabSizePadded,
      K: this.cfg.dModel,
      rowOffset: 0,
      hasBias: false,
      yOffset: 0,
    });

    const uMask = this._writeUniform([
      this.cfg.vocabSize,
      this.cfg.vocabSizePadded,
      skipStaticMask ? 1 : 0,
      Math.min(64, bannedIds.length),
    ]);
    const bgMask = device.createBindGroup({
      layout: this.pipelines.dec_logit_argmax.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: uMask },
        { binding: 1, resource: { buffer: this.pool.get('LOGITS') } },
        { binding: 2, resource: { buffer: this.staticMaskBuf } },
        { binding: 3, resource: { buffer: this.bannedIdsBuf } },
        { binding: 4, resource: { buffer: this.pool.get('ARGMAX_OUT') } },
      ],
    });
    const pMask = enc.beginComputePass();
    pMask.setPipeline(this.pipelines.dec_logit_argmax);
    pMask.setBindGroup(0, bgMask);
    pMask.dispatchWorkgroups(1);
    pMask.end();

    device.queue.submit([enc.finish()]);
    const res = await this._readbackU32(this.pool.get('ARGMAX_OUT'), 2);
    const dv = new DataView(res.buffer);
    return { tokenId: res[0], logit: dv.getFloat32(4, true) };
  }

  /**
   * Executes full greedy Whisper decoding loop and streams decoded text via WhisperTokenizer.
   */
  async decode(encoderHiddenStatesBuf, tokenizer, {
    language = 'auto',
    maxNewTokens = 16,
    noRepeatNgramSize = 3,
    onTokenText = null,
    onProgress = null,
  } = {}) {
    // 1. Precompute Cross-KV (flush every 2 layers to avoid Safari Metal watchdog on 12-layer Small!)
    if (onProgress) onProgress('  decoder: compiling pipelines...');
    await this.compilePipelines();
    if (onProgress) onProgress(`  decoder: precomputing Cross-KV (${this.cfg.decoderLayers} layers)...`);
    await this.precomputeCrossKV(encoderHiddenStatesBuf, onProgress);
    if (onProgress) onProgress('  decoder: Cross-KV ready, running pos=0 (lang=auto)...');

    const st = this.cfg.specialTokens;
    const tokens = [st.sot];
    let detectedLanguageToken = null;
    let detectedLanguageCode = null;
    let lmHeadCalls = 0;

    // pos = 0: <|startoftranscript|>
    await this._forwardOneTokenToNormH(st.sot, 0);
    if (language === 'auto') {
      const langPick = await this._detectLanguageAtPos0();
      detectedLanguageToken = langPick.tokenId;
      detectedLanguageCode = tokenizer?.getLanguageCodeFromTokenId(detectedLanguageToken) ?? null;
      lmHeadCalls += 1;
      tokens.push(detectedLanguageToken);
      if (onProgress) onProgress(`  decoder: pos=0 detected lang=${detectedLanguageCode} (id=${detectedLanguageToken})`);
    } else {
      const langId = typeof language === 'number' ? language : tokenizer.getLanguageTokenId(language);
      tokens.push(langId);
    }

    // pos = 1 (language) & pos = 2 (transcribe): SKIP lm_head!
    tokens.push(st.transcribe, st.noTimestamps);
    await this._forwardOneTokenToNormH(tokens[1], 1);
    await this._forwardOneTokenToNormH(tokens[2], 2);
    if (onProgress) onProgress('  decoder: prompt prefetched (pos=1,2 skipped lm_head), generating tokens...');

    // pos = 3..max: text generation
    const streamDecoder = tokenizer ? tokenizer.createStreamDecoder({ skipSpecialTokens: true }) : null;
    const generatedTextTokens = [];
    let decodedText = '';
    let pos = 3;

    for (let step = 0; step < maxNewTokens && pos < this.cfg.maxDecoderTokens; step++) {
      await this._forwardOneTokenToNormH(tokens[pos], pos);
      const banned = step === 0
        ? [...this.cfg.beginSuppressTokens]
        : computeNoRepeatNgramBannedIds(generatedTextTokens, noRepeatNgramSize);

      const pick = await this._computeLmHeadAndArgmax({
        skipStaticMask: false,
        bannedIds: banned,
      });
      lmHeadCalls += 1;
      tokens.push(pick.tokenId);

      if (pick.tokenId === st.eot) break;
      generatedTextTokens.push(pick.tokenId);

      if (streamDecoder) {
        const piece = streamDecoder.pushToken(pick.tokenId);
        if (piece) {
          decodedText += piece;
          if (onTokenText) onTokenText(piece, pick.tokenId);
        }
      }
      pos += 1;
    }

    if (streamDecoder) {
      decodedText += streamDecoder.flush();
    }

    return {
      tokens,
      generatedTextTokens,
      detectedLanguageToken,
      detectedLanguageCode,
      decodedText,
      lmHeadCalls,
    };
  }
}
