import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import {
  appendCpuFallbackRecommendation,
  calculateSplitProgress,
  classifySplitError,
  decodeFloat16ToFloat32,
  encodeFloat32ToFloat16,
  isHybridGpuSplitProfile,
  isWebGpuRuntimeError,
  planSplitMacroBatch,
  resolveAdaptiveDecoderBatchLimits,
  resolveSplitModelProfile,
  resolveSplitStreamingWindowSeconds,
  shouldUseSplitWhisperRunner,
} from '../src/features/transcription/splitWhisperPlan.js';

const catalogRaw = await readFile(new URL('../public/config/models.json', import.meta.url), 'utf8');
const catalog = JSON.parse(catalogRaw);

test('models.json defines verified Hybrid GPU/WASM splitMobileProfile ONLY for Small on mobile', () => {
  const byId = new Map(catalog.models.map((m) => [m.id, m]));

  const medium = byId.get('whisper-medium-multilingual');
  const turbo = byId.get('whisper-large-v3-turbo');
  const turboUk = byId.get('whisper-large-v3-turbo-uk');
  const small = byId.get('whisper-small-multilingual');
  const tiny = byId.get('whisper-tiny-multilingual');

  // Small activates Hybrid Split on Auto AND explicit GPU when WebGPU is available
  const smallIosAuto = resolveSplitModelProfile(small, {
    platform: 'ios',
    devicePreference: 'auto',
    webgpuAvailable: true,
  });
  assert.ok(smallIosAuto);
  assert.equal(smallIosAuto.executionProvider, 'webgpu');
  assert.equal(smallIosAuto.encoderExecutionProvider, 'webgpu');
  assert.equal(smallIosAuto.decoderExecutionProvider, 'wasm');
  assert.equal(smallIosAuto.maxBatchSegments, 1);
  assert.equal(smallIosAuto.encoderArtifact, 'onnx/encoder_model_fp16.onnx');
  assert.equal(smallIosAuto.decoderArtifact, 'onnx/decoder_model_merged_quantized.onnx');
  assert.equal(smallIosAuto.numMelBins, 80);
  assert.equal(smallIosAuto.hiddenSize, 768);
  assert.equal(isHybridGpuSplitProfile(smallIosAuto), true);

  const smallIosGpu = resolveSplitModelProfile(small, {
    platform: 'ios',
    devicePreference: 'webgpu',
    webgpuAvailable: true,
  });
  assert.deepEqual(smallIosGpu, smallIosAuto);

  // Explicit CPU (wasm) OR missing WebGPU falls back cleanly to standard Small CPU
  assert.equal(
    resolveSplitModelProfile(small, { platform: 'ios', devicePreference: 'wasm', webgpuAvailable: true }),
    null,
  );
  assert.equal(
    resolveSplitModelProfile(small, { platform: 'ios', devicePreference: 'auto', webgpuAvailable: false }),
    null,
  );

  // Medium, Large-v3 Turbo, Large-v3 Turbo UK, Tiny must NOT have split mobile profiles
  assert.equal(resolveSplitModelProfile(medium, { platform: 'ios' }), null);
  assert.equal(resolveSplitModelProfile(turbo, { platform: 'ios' }), null);
  assert.equal(resolveSplitModelProfile(turboUk, { platform: 'ios' }), null);
  assert.equal(resolveSplitModelProfile(tiny, { platform: 'ios' }), null);

  // Desktop must NEVER activate split mobile profile
  assert.equal(resolveSplitModelProfile(small, { platform: 'desktop', devicePreference: 'auto' }), null);
  assert.equal(resolveSplitModelProfile(small, { platform: 'desktop', devicePreference: 'webgpu' }), null);
});

test('shouldUseSplitWhisperRunner routes ONLY mobile file mode with WebGPU for verified Small split profile', () => {
  const medium = catalog.models.find((m) => m.id === 'whisper-medium-multilingual');
  const small = catalog.models.find((m) => m.id === 'whisper-small-multilingual');

  assert.equal(
    shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'file', devicePreference: 'auto', webgpuAvailable: true }),
    true,
  );
  assert.equal(
    shouldUseSplitWhisperRunner({ model: small, platform: 'android', mode: 'file', devicePreference: 'auto', webgpuAvailable: true }),
    true,
  );
  assert.equal(
    shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'file', devicePreference: 'webgpu', webgpuAvailable: true }),
    true,
  );

  // Strictly forbidden on Desktop, Live, Rec, explicit CPU, no WebGPU, or unverified models
  assert.equal(shouldUseSplitWhisperRunner({ model: small, platform: 'desktop', mode: 'file' }), false);
  assert.equal(shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'live' }), false);
  assert.equal(shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'rec' }), false);
  assert.equal(shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'file', devicePreference: 'wasm' }), false);
  assert.equal(
    shouldUseSplitWhisperRunner({ model: small, platform: 'ios', mode: 'file', devicePreference: 'auto', webgpuAvailable: false }),
    false,
  );
  assert.equal(shouldUseSplitWhisperRunner({ model: medium, platform: 'ios', mode: 'file' }), false);
});

test('appendCpuFallbackRecommendation adds guidance once without duplicating text', () => {
  const withHint = appendCpuFallbackRecommendation('Не вдалося виконати розпізнавання.');
  assert.match(withHint, /режим CPU/);
  assert.match(withHint, /повільніший, але стабільніший/);
  assert.equal(appendCpuFallbackRecommendation(withHint), withHint);
  assert.equal(isHybridGpuSplitProfile({ executionProvider: 'wasm', encoderExecutionProvider: 'wasm', decoderExecutionProvider: 'wasm' }), false);
  assert.equal(isHybridGpuSplitProfile(null), false);
  assert.equal(
    isWebGpuRuntimeError(new Error('failed to call OrtRun(). buffer_manager.cc:669 MapAsyncStatus value: 3')),
    true,
  );
  assert.equal(isWebGpuRuntimeError(new Error('WebGPU error scope failed')), true);
  assert.equal(isWebGpuRuntimeError(new Error('RangeError: Out of memory')), false);
  assert.equal(
    isWebGpuRuntimeError(new Error('no available backend found. ERR: [webgpu] RangeError: Out of memory')),
    false,
  );
});

test('adapts decoder macro-batch limits and split streaming window to audio duration', () => {
  // Short clip (<= 60s): 1 Decoder launch covers up to 6 segments / 65s
  assert.deepEqual(resolveAdaptiveDecoderBatchLimits(51), {
    maxDecoderBatchSegments: 6,
    maxDecoderBatchAudioSeconds: 65,
  });
  // Medium clip (1..3 min): faster first partial text (4 segments / 60s)
  assert.deepEqual(resolveAdaptiveDecoderBatchLimits(120), {
    maxDecoderBatchSegments: 4,
    maxDecoderBatchAudioSeconds: 60,
  });
  // Long recording (> 3 min): 6 segments / 90s paired with 90s streaming window
  assert.deepEqual(resolveAdaptiveDecoderBatchLimits(2400), {
    maxDecoderBatchSegments: 6,
    maxDecoderBatchAudioSeconds: 90,
  });
  assert.equal(resolveSplitStreamingWindowSeconds(120), 60);
  assert.equal(resolveSplitStreamingWindowSeconds(2400), 90);
});

test('resolveSplitModelProfile rejects artifacts exceeding maxSingleArtifactBytes safety cap', () => {
  const unsafeModel = {
    id: 'unsafe-model',
    splitMobileProfile: {
      platforms: ['ios'],
      executionProvider: 'wasm',
      encoderArtifact: 'onnx/encoder_model_fp16.onnx',
      encoderDtype: 'fp16',
      encoderBytes: 1_215_400_000,
      decoderArtifact: 'onnx/decoder_model_merged_q4.onnx',
      decoderDtype: 'q4',
      decoderBytes: 318_000_000,
      maxSingleArtifactBytes: 524_288_000,
      numMelBins: 128,
      hiddenSize: 1280,
      maxSourcePositions: 1500,
    },
  };
  assert.equal(resolveSplitModelProfile(unsafeModel, { platform: 'ios' }), null);
});

test('planSplitMacroBatch handles variable-duration VAD segments cleanly', () => {
  const segments = [
    { start: 0, end: 12 },   // 12s
    { start: 13, end: 41 },  // 28s -> sum 40s
    { start: 42, end: 71 },  // 29s -> sum 69s (exceeds 50s cap if maxAudioSeconds=50)
    { start: 72, end: 76 },  // 4s
  ];

  const b1 = planSplitMacroBatch(segments, { startIndex: 0, maxSegments: 3, maxAudioSeconds: 50 });
  assert.equal(b1.items.length, 2);
  assert.equal(b1.nextIndex, 2);
  assert.equal(b1.batchAudioSeconds, 40);

  const b2 = planSplitMacroBatch(segments, { startIndex: b1.nextIndex, maxSegments: 3, maxAudioSeconds: 50 });
  assert.equal(b2.items.length, 2);
  assert.equal(b2.nextIndex, 4);
  assert.equal(b2.batchAudioSeconds, 33);

  // Always includes at least 1 segment even if that single segment exceeds maxAudioSeconds
  const bLong = planSplitMacroBatch([{ start: 0, end: 45 }], { startIndex: 0, maxSegments: 2, maxAudioSeconds: 20 });
  assert.equal(bLong.items.length, 1);
  assert.equal(bLong.nextIndex, 1);
});

test('calculateSplitProgress stays strictly monotonic across encode and decode phases', () => {
  let prev = null;
  const steps = [
    { completed: 0, batch: 30, phase: 'encode', frac: 0.5 },
    { completed: 0, batch: 30, phase: 'encode', frac: 1.0 },
    { completed: 0, batch: 30, phase: 'decode', frac: 0.2 },
    { completed: 0, batch: 30, phase: 'decode', frac: 1.0 },
    { completed: 30, batch: 30, phase: 'encode', frac: 0.5 },
    { completed: 30, batch: 30, phase: 'decode', frac: 1.0 },
  ];

  for (const s of steps) {
    const next = calculateSplitProgress({
      completedAudioSeconds: s.completed,
      batchAudioSeconds: s.batch,
      totalAudioSeconds: 60,
      phase: s.phase,
      phaseFraction: s.frac,
      previousProgress: prev,
    });
    assert.ok(next >= 1 && next <= 99);
    if (prev !== null) {
      assert.ok(next >= prev, `Progress regressed from ${prev} to ${next}`);
    }
    prev = next;
  }
  assert.equal(prev, 99);
});

test('Float32 <-> Float16 conversion preserves hidden state precision and handles edge values', () => {
  const input = new Float32Array([0, -0, 1.0, -2.5, 0.0001220703125, 12.75, -42.125, 1e10, -1e10, Number.NaN]);
  const f16 = encodeFloat32ToFloat16(input);
  assert.ok(f16 instanceof Uint16Array);
  assert.equal(f16.length, input.length);

  const restored = decodeFloat16ToFloat32(f16);
  assert.ok(restored instanceof Float32Array);
  assert.equal(restored[0], 0);
  assert.ok(Math.abs(restored[2] - 1.0) < 1e-4);
  assert.ok(Math.abs(restored[3] - -2.5) < 1e-3);
  assert.ok(Math.abs(restored[4] - 0.0001220703125) < 1e-5);
  assert.ok(Math.abs(restored[5] - 12.75) < 1e-2);
  assert.ok(Math.abs(restored[6] - -42.125) < 0.1);
  // Overflow clamped to finite FP16 max (+/-65504), NaN preserved as IEEE 754 NaN
  assert.equal(restored[7], 65504);
  assert.equal(restored[8], -65504);
  assert.ok(Number.isNaN(restored[9]));
});

test('classifySplitError distinguishes session-init-oom from inference-oom and storage quota', () => {
  const abortErr = new DOMException('Cancelled', 'AbortError');
  assert.deepEqual(classifySplitError(abortErr), { kind: 'abort', retryableWithSmallerBatch: false });

  const quotaErr = new Error('Storage full');
  quotaErr.name = 'QuotaExceededError';
  assert.deepEqual(classifySplitError(quotaErr), { kind: 'storage-quota', retryableWithSmallerBatch: false });

  const initOom = new Error('RangeError: Out of memory');
  assert.deepEqual(classifySplitError(initOom, { stage: 'session-init' }), {
    kind: 'session-init-oom',
    retryableWithSmallerBatch: false,
  });

  const inferOom = new Error('RuntimeError: memory access out of bounds');
  assert.deepEqual(classifySplitError(inferOom, { stage: 'inference' }), {
    kind: 'inference-oom',
    retryableWithSmallerBatch: true,
  });

  assert.deepEqual(classifySplitError(new Error('Invalid ONNX graph'), { stage: 'inference' }), {
    kind: 'fatal',
    retryableWithSmallerBatch: false,
  });
});
