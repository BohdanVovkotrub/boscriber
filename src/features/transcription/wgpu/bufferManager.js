/**
 * Static GPU buffer pool & chunked upload manager (Stage 21.1).
 *
 * Design invariants (EXPERT-02 / EXPERT-05):
 * - Zero createBuffer() / destroy() calls inside layer or token loops.
 * - Configurable H_A / H_B precision ('fp32' default for correctness; 'fp16' opt-in).
 * - Static 2-slot weight ring (SlotA / SlotB) for OPFS k-2 streaming of Large-v3 Turbo.
 * - Configurable FFN scratch ('2B-Full' vs '2B-LowMem').
 * - Chunked queue.writeBuffer (<= 4 MiB chunks) to bound transient WebKit XPC staging.
 */

import { STORAGE_ALIGNMENT_BYTES } from './modelConfig.js';
import { alignUp, computeEncoderLayerLayout } from './weightLayout.js';

/**
 * Pure analytical planner calculating exact GPUBuffer pool sizes for any model & runtime options.
 * Used both for buffer allocation and for offline unit-test verification against Gate 0/Errata C1.
 */
export function planStaticBufferPool(cfg, runtimeOpts) {
  const d = cfg.dModel;
  const dFfn = cfg.dFfn;
  const T = cfg.encoderSeqLen;
  const TMaxDec = cfg.maxDecoderTokens;
  const hElemBytes = runtimeOpts.hBufferPrecision === 'fp32' || runtimeOpts.useF16 === false ? 4 : 2;
  const actElemBytes = runtimeOpts.useF16 === false ? 4 : 2; // FP16 on shader-f16 devices, FP32 on fallback

  const encLayer = computeEncoderLayerLayout(cfg, runtimeOpts.weightQuant);
  const ffnHalfCols = dFfn / 2;
  const scratch2BFullBytes = alignUp(2 * d * ffnHalfCols * actElemBytes, STORAGE_ALIGNMENT_BYTES); // 12.50 MiB FP16 for Turbo
  const scratch2BLowMemBytes = alignUp(d * ffnHalfCols * actElemBytes, STORAGE_ALIGNMENT_BYTES); // 6.25 MiB FP16 for Turbo
  const wFp16ScratchBytes = (runtimeOpts.weightQuant === 'q4_0' || runtimeOpts.weightQuant === 'q8_0')
    ? (runtimeOpts.ffnStrategy === '2B-LowMem' ? scratch2BLowMemBytes : scratch2BFullBytes)
    : alignUp(d * d * actElemBytes, STORAGE_ALIGNMENT_BYTES); // Needed by Decoder Q4_0 Cross-KV precompute even when Encoder is FP16!

  // FFN_TILE holds second half of sequence [ceil(T/2), dFfn] while idle CONV1_OUT holds first half -> 1x dequant/layer!
  const ffnHalfSeq = Math.ceil(T / 2);
  const ffnTileBytes = alignUp(ffnHalfSeq * dFfn * actElemBytes, STORAGE_ALIGNMENT_BYTES);

  const buffers = {
    // Encoder ping-pong residual buffers (configurable FP32 or FP16, no clamp)
    H_A: alignUp(T * d * hElemBytes, STORAGE_ALIGNMENT_BYTES),
    H_B: alignUp(T * d * hElemBytes, STORAGE_ALIGNMENT_BYTES),
    // LayerNorm FP16 output / Attention output scratch
    LN_OUT: alignUp(T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    // Q, K, V projections
    Q: alignUp(T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    K: alignUp(T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    V: alignUp(T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    ATTN_OUT: alignUp(T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    // Conv1D stem intermediate [dModel, 2*T] (e.g., [1280, 3000] = 7.32 MiB FP16)
    CONV1_OUT: alignUp(d * cfg.encoderInputFrames * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    // Log-Mel input [nMels, 2*T]
    MEL_IN: alignUp(cfg.nMels * cfg.encoderInputFrames * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    // Dequantized FP16 weight scratch (2B-Full / 2B-LowMem)
    W_FP16_SCRATCH: wFp16ScratchBytes,
    // Sequence-tiled FFN intermediate
    FFN_TILE: ffnTileBytes,
    // Decoder static KV caches (FP16)
    CROSS_KV: alignUp(cfg.decoderLayers * 2 * T * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    SELF_KV: alignUp(cfg.decoderLayers * 2 * TMaxDec * d * actElemBytes, STORAGE_ALIGNMENT_BYTES),
    // Decoder M=1 activation & logits buffers (ping-pong DEC_H_A/DEC_H_B + DEC_LN_OUT to avoid aliasing)
    DEC_H_A: alignUp(d * 4, STORAGE_ALIGNMENT_BYTES),
    DEC_H_B: alignUp(d * 4, STORAGE_ALIGNMENT_BYTES),
    DEC_LN_OUT: alignUp(d * 4, STORAGE_ALIGNMENT_BYTES),
    DEC_QKV: alignUp(3 * d * 4, STORAGE_ALIGNMENT_BYTES),
    DEC_ATTN_OUT: alignUp(d * 4, STORAGE_ALIGNMENT_BYTES),
    DEC_FFN: alignUp(dFfn * 4, STORAGE_ALIGNMENT_BYTES),
    LOGITS: alignUp(cfg.vocabSizePadded * 4, STORAGE_ALIGNMENT_BYTES),
    ARGMAX_OUT: alignUp(16, STORAGE_ALIGNMENT_BYTES),
    // Uniform ring buffer (2048 x 256-B aligned slots = 512 KiB; fits full 12L Decoder or 32L Encoder cleanly)
    UNIFORM_RING: 2048 * STORAGE_ALIGNMENT_BYTES,
  };

  if (runtimeOpts.streamingMode === 'opfs-2slot') {
    buffers.ENC_SLOT_A = encLayer.totalBytes;
    buffers.ENC_SLOT_B = encLayer.totalBytes;
  }

  let totalBytes = 0;
  for (const sz of Object.values(buffers)) {
    totalBytes += sz;
  }

  return {
    buffers,
    totalBytes,
    totalMiB: totalBytes / (1024 * 1024),
    encLayerBytes: encLayer.totalBytes,
  };
}

/**
 * Uploads a Uint8Array into a GPUBuffer in bounded <= chunkBytes chunks (default 4 MiB)
 * to avoid oversized WebKit XPC/IPC staging allocations.
 */
export function writeBufferChunked(queue, gpuBuffer, dataBytes, dstOffset = 0, chunkBytes = 4 * 1024 * 1024) {
  const bytes = dataBytes instanceof Uint8Array
    ? dataBytes
    : new Uint8Array(dataBytes.buffer, dataBytes.byteOffset, dataBytes.byteLength);

  if (bytes.byteLength % 4 !== 0 || dstOffset % 4 !== 0) {
    throw new Error(`writeBufferChunked requires 4-byte alignment (offset=${dstOffset}, len=${bytes.byteLength})`);
  }
  const alignedChunk = Math.max(256, Math.floor(chunkBytes / 4) * 4);
  let chunks = 0;
  for (let off = 0; off < bytes.byteLength; off += alignedChunk) {
    const len = Math.min(alignedChunk, bytes.byteLength - off);
    queue.writeBuffer(gpuBuffer, dstOffset + off, bytes.buffer, bytes.byteOffset + off, len);
    chunks += 1;
  }
  return chunks;
}

export class StaticGpuBufferPool {
  constructor(gpuCtx, cfg, runtimeOpts) {
    this.gpuCtx = gpuCtx;
    this.cfg = cfg;
    this.runtimeOpts = runtimeOpts;
    this.plan = planStaticBufferPool(cfg, runtimeOpts);
    this.buffers = new Map();
  }

  allocateAll() {
    const USAGE_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const USAGE_WEIGHT = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;

    for (const [name, size] of Object.entries(this.plan.buffers)) {
      if (size <= 0) continue;
      // DecoderRunner manages dedicated split K/V caches; skip duplicate pool KV allocation to save 38–68 MiB VRAM on iOS
      if (name === 'CROSS_KV' || name === 'SELF_KV') continue;
      let usage = USAGE_RW;
      if (name === 'UNIFORM_RING') {
        usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
      } else if (name === 'ENC_SLOT_A' || name === 'ENC_SLOT_B') {
        usage = USAGE_WEIGHT;
      }
      const buf = this.gpuCtx.createTrackedBuffer({
        label: `pool-${name}`,
        size,
        usage,
      });
      this.buffers.set(name, buf);
    }

    // Small staging readback buffer for ARGMAX (4B) and lang=auto pos=0 (400B)
    this.buffers.set(
      'READBACK_SMALL',
      this.gpuCtx.createTrackedBuffer({
        label: 'pool-READBACK_SMALL',
        size: 1024,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
    );

    return this.plan;
  }

  get(name) {
    const b = this.buffers.get(name);
    if (!b) throw new Error(`Buffer "${name}" not allocated in StaticGpuBufferPool`);
    return b;
  }

  destroyAll() {
    for (const buf of this.buffers.values()) {
      this.gpuCtx.destroyTrackedBuffer(buf);
    }
    this.buffers.clear();
  }
}
