/**
 * Production DedicatedWorker for Zero-ONNX WebGPU/WGSL Whisper (Large-v3 Turbo 100% Q8_0).
 *
 * Accepts pre-segmented Silero VAD Float32Array segments from useWhisperController,
 * caches 32 Encoder layers in OPFS (SyncAccessHandle, zero-alloc 4 MiB staging),
 * executes 2-slot k-2 streaming Encoder + 4L Q8_0 GPU Decoder, and streams partial
 * transcripts back with clean Stop / Pause / Resume support.
 */

import { getModelConfig, resolveRuntimeOptions, STORAGE_ALIGNMENT_BYTES } from './modelConfig.js';
import { WhisperWebGpuContext } from './gpuContext.js';
import { StaticGpuBufferPool, writeBufferChunked } from './bufferManager.js';
import { InMemoryLayerStore, OpfsLayerStore } from './opfsWeightStore.js';
import { buildStftMelShader } from './shaders.js';
import { WhisperEncoderRunner } from './encoderRunner.js';
import { WhisperDecoderRunner } from './decoderRunner.js';
import { WhisperTokenizer } from './tokenizer.js';
import { alignUp, unpackFloat16ArrayToFloat32 } from './weightLayout.js';

let stopRequested = false;
let paused = false;
let resumeResolvers = [];

function waitWhilePaused() {
  if (!paused || stopRequested) return Promise.resolve();
  return new Promise((resolve) => {
    resumeResolvers.push(resolve);
  });
}

function releasePausedWaiters() {
  const list = resumeResolvers;
  resumeResolvers = [];
  for (const r of list) r();
}

function buildHannWindow(nFft = 400) {
  const win = new Float32Array(nFft);
  for (let n = 0; n < nFft; n++) {
    win[n] = 0.5 * (1.0 - Math.cos((2 * Math.PI * n) / nFft));
  }
  return win;
}

function prepareWhisperPcm30s(pcm16k, nFft = 400) {
  const chunkLen = 480000;
  const pad = Math.floor(nFft / 2);
  const base = new Float32Array(chunkLen);
  const avail = Math.max(0, Math.min(chunkLen, pcm16k.length));
  if (avail > 0) base.set(pcm16k.subarray(0, avail), 0);
  const padded = new Float32Array(chunkLen + 2 * pad);
  padded.set(base, pad);
  for (let i = 0; i < pad; i++) padded[pad - 1 - i] = base[i + 1];
  for (let i = 0; i < pad; i++) padded[pad + chunkLen + i] = base[chunkLen - 2 - i];
  return padded;
}

async function computeLogMelOnGpu(gpuCtx, cfg, melFiltersF32, pcmPadded) {
  const device = gpuCtx.device;
  const useF16 = gpuCtx.useF16;
  const numFrames = cfg.encoderInputFrames;
  const nMels = cfg.nMels;
  const nFft = cfg.nFft;
  const hop = cfg.hopLength;

  const pipe = await gpuCtx.getOrCompilePipeline('prod_stft_mel', buildStftMelShader({ useF16 }));
  const hann = buildHannWindow(nFft);
  const mkBuf = (label, arr) => {
    const b = gpuCtx.createTrackedBuffer({
      label,
      size: alignUp(arr.byteLength, STORAGE_ALIGNMENT_BYTES),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    writeBufferChunked(device.queue, b, arr);
    return b;
  };

  const pcmBuf = mkBuf('stft-pcm', pcmPadded);
  const hannBuf = mkBuf('stft-hann', hann);
  const filtBuf = mkBuf('stft-filters', melFiltersF32);
  const outElems = nMels * numFrames;
  const outByteLen = alignUp(outElems * (useF16 ? 2 : 4), STORAGE_ALIGNMENT_BYTES);
  const outBuf = gpuCtx.createTrackedBuffer({
    label: 'stft-mel-raw',
    size: outByteLen,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const uBuf = gpuCtx.createTrackedBuffer({
    label: 'stft-uniform',
    size: 32,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(uBuf, 0, new Uint32Array([numFrames, nMels, nFft, hop, pcmPadded.length, 0, 0, 0]));

  const bg = device.createBindGroup({
    layout: pipe.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uBuf } },
      { binding: 1, resource: { buffer: pcmBuf } },
      { binding: 2, resource: { buffer: hannBuf } },
      { binding: 3, resource: { buffer: filtBuf } },
      { binding: 4, resource: { buffer: outBuf } },
    ],
  });

  const enc = device.createCommandEncoder({ label: 'prod-stft-pass' });
  const pass = enc.beginComputePass();
  pass.setPipeline(pipe);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(numFrames);
  pass.end();

  const staging = device.createBuffer({
    size: outByteLen,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  enc.copyBufferToBuffer(outBuf, 0, staging, 0, outByteLen);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ, 0, outByteLen);

  let rawMelF32;
  if (useF16) {
    const u16 = new Uint16Array(staging.getMappedRange(0, outElems * 2).slice(0));
    rawMelF32 = unpackFloat16ArrayToFloat32(u16);
  } else {
    rawMelF32 = new Float32Array(staging.getMappedRange(0, outElems * 4).slice(0));
  }
  staging.unmap();
  staging.destroy();

  gpuCtx.destroyTrackedBuffer(pcmBuf);
  gpuCtx.destroyTrackedBuffer(hannBuf);
  gpuCtx.destroyTrackedBuffer(filtBuf);
  gpuCtx.destroyTrackedBuffer(outBuf);
  gpuCtx.destroyTrackedBuffer(uBuf);

  let maxV = -Infinity;
  for (let i = 0; i < rawMelF32.length; i++) if (rawMelF32[i] > maxV) maxV = rawMelF32[i];
  const floor = maxV - 8.0;
  for (let i = 0; i < rawMelF32.length; i++) rawMelF32[i] = (Math.max(rawMelF32[i], floor) + 4.0) / 4.0;
  return rawMelF32;
}

async function prepareLayerStore(manifest, baseUrl, runtimeOpts, onStatus, onDownloadProgress) {
  const encUrl = `${baseUrl}/${manifest.encoderLayersFile}`;
  const layerSize = manifest.encoderLayerByteLength;
  const layerCount = manifest.encoderLayerOffsets.length;

  if (runtimeOpts.streamingMode === 'opfs-2slot' && typeof navigator !== 'undefined' && navigator.storage?.getDirectory) {
    const opfsName = `${manifest.modelId}_enc_${manifest.weightQuant}.wgpu.bin`;
    const store = new OpfsLayerStore(opfsName, manifest.encoderLayerOffsets, layerSize, runtimeOpts.uploadChunkBytes);
    await store.open({ create: true });
    const cachedSize = await store.getSize();
    if (cachedSize !== manifest.encoderLayersTotalBytes) {
      onStatus('Завантаження шарів моделі у локальний кеш…');
      for (let l = 0; l < layerCount; l++) {
        if (stopRequested) throw new DOMException('Stopped by user', 'AbortError');
        const start = manifest.encoderLayerOffsets[l];
        const end = start + layerSize - 1;
        const r = await fetch(encUrl, { headers: { Range: `bytes=${start}-${end}` } });
        if (!r.ok) throw new Error(`Не вдалося завантажити шар ${l + 1}/${layerCount} (HTTP ${r.status}).`);
        const bytes = new Uint8Array(await r.arrayBuffer());
        await store.writeLayer(l, bytes);
        onDownloadProgress(Math.round(((l + 1) / layerCount) * 100));
      }
    }
    return store;
  }

  onStatus('Завантаження шарів моделі…');
  const res = await fetch(encUrl);
  if (!res.ok) throw new Error(`Не вдалося завантажити ваги моделі (HTTP ${res.status}).`);
  const allBytes = new Uint8Array(await res.arrayBuffer());
  const blobs = manifest.encoderLayerOffsets.map((off) => allBytes.subarray(off, off + layerSize));
  return new InMemoryLayerStore(blobs, runtimeOpts.uploadChunkBytes);
}

// Persistent session inside Worker so multi-window long files reuse GPU pool & OPFS handle!
let loadedBaseUrl = null;
let loadedState = null;

async function ensureLoaded(profile, onStatus, onDownloadProgress) {
  if (loadedState && loadedBaseUrl === profile.baseUrl && loadedState.gpuCtx.deviceLostCount === 0) {
    return loadedState;
  }
  disposeLoaded();

  const cfg = getModelConfig(profile.modelId);
  onStatus('Завантаження конфігурації моделі…');
  const [manifest, vocabPieces] = await Promise.all([
    fetch(`${profile.baseUrl}/manifest.json`).then((r) => {
      if (!r.ok) throw new Error(`Маніфест моделі не знайдено (${profile.baseUrl}/manifest.json, HTTP ${r.status}).`);
      return r.json();
    }),
    fetch(`${profile.baseUrl}/vocab_pieces.json`).then((r) => {
      if (!r.ok) throw new Error(`Словник моделі не знайдено (HTTP ${r.status}).`);
      return r.json();
    }),
  ]);

  let languageCodes = null;
  if (manifest.langToId && typeof manifest.langToId === 'object') {
    languageCodes = Object.entries(manifest.langToId)
      .map(([tag, id]) => [tag.replace(/^<\|/, '').replace(/\|>$/, ''), Number(id)])
      .sort((a, b) => a[1] - b[1])
      .map(([code]) => code);
  }
  const tokenizer = new WhisperTokenizer(cfg, { idToPiece: new Map(vocabPieces), languageCodes });

  const gpuCtx = new WhisperWebGpuContext({ preferShaderF16: true, attentionProfile: 'auto' });
  await gpuCtx.init();
  const runtimeOpts = resolveRuntimeOptions(cfg, {
    hBufferPrecision: 'fp32',
    useF16: gpuCtx.useF16,
    weightQuant: manifest.weightQuant ?? 'q8_0',
    decoderQuant: manifest.decoderQuant ?? 'q8_0',
    embeddingQuant: manifest.embeddingQuant ?? 'q8_0',
    streamingMode: cfg.defaultStreamingMode,
  });

  onStatus('Завантаження ваг декодера…');
  const staticRes = await fetch(`${profile.baseUrl}/${manifest.staticFile}`);
  if (!staticRes.ok) throw new Error(`Не вдалося завантажити ваги декодера (HTTP ${staticRes.status}).`);
  let staticBytes = new Uint8Array(await staticRes.arrayBuffer());

  const layerStore = await prepareLayerStore(manifest, profile.baseUrl, runtimeOpts, onStatus, onDownloadProgress);

  const pool = new StaticGpuBufferPool(gpuCtx, cfg, runtimeOpts);
  pool.allocateAll();

  const encRunner = new WhisperEncoderRunner(gpuCtx, pool, cfg, runtimeOpts);
  encRunner.uploadStemBinary(staticBytes, manifest.stem);

  const decRunner = new WhisperDecoderRunner(gpuCtx, pool, cfg, runtimeOpts);
  decRunner.uploadPackedBinary(staticBytes, manifest);

  const melSpec = manifest.stem.melFiltersF32;
  const melFiltersF32 = new Float32Array(
    staticBytes.buffer,
    staticBytes.byteOffset + melSpec.offset,
    melSpec.byteLength / 4,
  ).slice(0);
  staticBytes = null;

  loadedBaseUrl = profile.baseUrl;
  loadedState = { cfg, tokenizer, gpuCtx, pool, encRunner, decRunner, layerStore, melFiltersF32 };
  return loadedState;
}

function disposeLoaded() {
  if (!loadedState) return;
  try { loadedState.layerStore?.close?.(); } catch {}
  try { loadedState.pool?.destroyAll?.(); } catch {}
  try { loadedState.gpuCtx?.destroy?.(); } catch {}
  loadedState = null;
  loadedBaseUrl = null;
}

// Maps Whisper pipeline language names (e.g. 'ukrainian') or ISO codes ('uk') to 2-letter code
const PIPELINE_LANG_TO_ISO = {
  ukrainian: 'uk', english: 'en', russian: 'ru', german: 'de', polish: 'pl', french: 'fr',
  spanish: 'es', italian: 'it', portuguese: 'pt', turkish: 'tr', chinese: 'zh', japanese: 'ja',
  korean: 'ko', arabic: 'ar', dutch: 'nl', czech: 'cs', slovak: 'sk', romanian: 'ro',
};

function resolveLangArg(language) {
  if (!language) return 'auto';
  const low = String(language).toLowerCase();
  return PIPELINE_LANG_TO_ISO[low] ?? low;
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'stop') {
    stopRequested = true;
    paused = false;
    releasePausedWaiters();
    return;
  }
  if (msg.type === 'pause') {
    paused = true;
    return;
  }
  if (msg.type === 'resume') {
    paused = false;
    releasePausedWaiters();
    return;
  }
  if (msg.type === 'dispose') {
    stopRequested = true;
    releasePausedWaiters();
    disposeLoaded();
    self.postMessage({ type: 'disposed' });
    return;
  }

  if (msg.type === 'transcribe-segments') {
    stopRequested = false;
    paused = false;
    const { profile, segments, language } = msg;
    const langCode = resolveLangArg(language);

    try {
      const state = await ensureLoaded(
        profile,
        (status) => self.postMessage({ type: 'status', status }),
        (percent) => self.postMessage({ type: 'download-progress', percent }),
      );

      const results = [];
      const totalSegments = segments.length;
      for (let i = 0; i < totalSegments; i++) {
        await waitWhilePaused();
        if (stopRequested) break;

        const seg = segments[i];
        self.postMessage({
          type: 'status',
          status: `Розпізнавання сегмента ${i + 1} з ${totalSegments} · GPU`,
        });

        const pcm30s = prepareWhisperPcm30s(seg.audio, state.cfg.nFft);
        const mel = await computeLogMelOnGpu(state.gpuCtx, state.cfg, state.melFiltersF32, pcm30s);

        let encOut;
        try {
          encOut = await state.encRunner.run(mel, {
            layerStore: state.layerStore,
            drainEachLayer: true,
            shouldStop: () => stopRequested,
            waitWhilePaused,
          });
        } catch (err) {
          if (err?.name === 'AbortError') break;
          throw err;
        }

        if (stopRequested) {
          state.gpuCtx.destroyTrackedBuffer(encOut.hiddenStatesBuffer);
          break;
        }

        const decOut = await state.decRunner.decode(encOut.hiddenStatesBuffer, state.tokenizer, {
          language: langCode,
          maxNewTokens: 384,
          noRepeatNgramSize: 4,
        });
        state.gpuCtx.destroyTrackedBuffer(encOut.hiddenStatesBuffer);

        const text = decOut.decodedText.trim();
        const completedSeg = {
          start: seg.absoluteStart,
          end: seg.absoluteEnd,
          text,
          language: decOut.detectedLanguageCode ?? undefined,
        };
        if (text) {
          results.push(completedSeg);
          self.postMessage({
            type: 'segment',
            segment: completedSeg,
            completedSegments: i + 1,
            totalSegments,
          });
        }
        self.postMessage({
          type: 'progress',
          percent: Math.round(((i + 1) / totalSegments) * 100),
          completedSegments: i + 1,
          totalSegments,
        });
      }

      self.postMessage({
        type: 'complete',
        stopped: stopRequested,
        segments: results,
      });
    } catch (err) {
      if (err?.name === 'AbortError') {
        self.postMessage({ type: 'complete', stopped: true, segments: [] });
        return;
      }
      disposeLoaded();
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
