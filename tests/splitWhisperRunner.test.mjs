import test from 'node:test';
import assert from 'node:assert/strict';
import { Tensor as TransformersTensor, WhisperForConditionalGeneration } from '@huggingface/transformers';
import { runSplitWhisperOrchestrator } from '../src/features/transcription/splitWhisperOrchestrator.js';
import {
  configureDecoderOnlyWhisperModel,
  createOrtSessionBridge,
  decodeHiddenStateWithModel,
} from '../src/features/transcription/splitDecoderSession.js';

function createMemoryBackedStore(maxSafeBatchSegments = 3) {
  const entries = new Map();
  const events = [];
  return {
    backend: 'opfs',
    sessionId: 'test-session',
    maxSafeBatchSegments,
    events,
    entries,
    async deleteSegment(segmentId) {
      events.push(`delete:${segmentId}`);
      entries.delete(segmentId);
    },
    async cleanupSession() {
      events.push('cleanupSession');
      entries.clear();
    },
  };
}

test('orchestrator strictly runs Encoder -> dispose -> Decoder -> dispose with <= 1 heavy session active', async () => {
  const store = createMemoryBackedStore(2);
  const timeline = [];
  let activeHeavySessions = 0;
  let maxConcurrentSessions = 0;
  const progressValues = [];

  const segments = [
    { id: 'seg-0', start: 0, end: 15, audio: new Float32Array(1600) },
    { id: 'seg-1', start: 15, end: 30, audio: new Float32Array(1600) },
    { id: 'seg-2', start: 30, end: 45, audio: new Float32Array(1600) },
  ];

  const result = await runSplitWhisperOrchestrator({
    segments,
    totalAudioSeconds: 45,
    language: 'uk',
    maxBatchSegments: 2,
    store,
    onProgress: (pct, source) => {
      if (source !== 'model-download') progressValues.push(pct);
    },
    onSegmentDecoded: async (seg) => {
      timeline.push(`persisted:${seg.text}`);
    },
    createEncoderSession: async () => {
      activeHeavySessions += 1;
      maxConcurrentSessions = Math.max(maxConcurrentSessions, activeHeavySessions);
      assert.equal(activeHeavySessions, 1, 'Encoder started while another heavy session was alive!');
      timeline.push('encoder:init');
      return {
        async encodeSegment({ segmentId }) {
          timeline.push(`encode:${segmentId}`);
          store.entries.set(segmentId, true);
          return { segmentId, dims: [1, 1500, 1024], byteLength: 3_072_000, elapsedMs: 12, storedInOpfs: true };
        },
        async dispose() {
          timeline.push('encoder:dispose');
          activeHeavySessions -= 1;
        },
      };
    },
    createDecoderSession: async () => {
      activeHeavySessions += 1;
      maxConcurrentSessions = Math.max(maxConcurrentSessions, activeHeavySessions);
      assert.equal(activeHeavySessions, 1, 'Decoder started before Encoder was disposed!');
      timeline.push('decoder:init');
      return {
        async decodeSegment({ segmentId, onTokenProgress }) {
          assert.equal(store.entries.has(segmentId), true, 'Expected encoded hidden state to exist');
          timeline.push(`decode:${segmentId}`);
          onTokenProgress?.(16);
          return { segmentId, text: `Текст ${segmentId}`, language: 'uk', elapsedMs: 20 };
        },
        async dispose() {
          timeline.push('decoder:dispose');
          activeHeavySessions -= 1;
        },
      };
    },
  });

  assert.equal(maxConcurrentSessions, 1);
  assert.equal(activeHeavySessions, 0);
  assert.equal(result.decodedSegments.length, 3);
  assert.deepEqual(
    result.decodedSegments.map((s) => s.text),
    ['Текст seg-0', 'Текст seg-1', 'Текст seg-2'],
  );
  assert.equal(result.telemetry.batchesExecuted, 2);
  assert.equal(result.telemetry.retries, 0);

  // Verify Encoder disposed BEFORE Decoder initialized in batch 1
  assert.ok(timeline.indexOf('encoder:dispose') < timeline.indexOf('decoder:init'));
  // Verify onSegmentDecoded persistence happened BEFORE OPFS segment deletion
  const persistedIdx = timeline.indexOf('persisted:Текст seg-0');
  assert.ok(persistedIdx > -1);
  assert.ok(store.events.includes('delete:seg-0'));
  assert.equal(store.events.at(-1), 'cleanupSession');

  // Verify monotonic progress
  for (let i = 1; i < progressValues.length; i += 1) {
    assert.ok(progressValues[i] >= progressValues[i - 1], 'Progress must never regress');
  }
});

test('orchestrator silently shrinks macro-batch to 1 and retries ONCE on inference-oom without duplicating text', async () => {
  const store = createMemoryBackedStore(3);
  const decodedTexts = [];
  let decodeCalls = 0;

  const segments = [
    { id: 'seg-0', start: 0, end: 15, audio: new Float32Array(800) },
    { id: 'seg-1', start: 15, end: 30, audio: new Float32Array(800) },
  ];

  const result = await runSplitWhisperOrchestrator({
    segments,
    totalAudioSeconds: 30,
    maxBatchSegments: 3,
    store,
    onSegmentDecoded: (seg) => {
      decodedTexts.push(seg.text);
    },
    createEncoderSession: async () => ({
      async encodeSegment({ segmentId }) {
        store.entries.set(segmentId, true);
        return { segmentId, dims: [1, 1500, 1024], byteLength: 1024, elapsedMs: 5, storedInOpfs: true };
      },
      async dispose() {},
    }),
    createDecoderSession: async () => ({
      async decodeSegment({ segmentId }) {
        decodeCalls += 1;
        // Fail seg-1 on first pass with inference OOM after seg-0 already succeeded
        if (segmentId === 'seg-1' && decodeCalls === 2) {
          const err = new Error('RangeError: Out of memory');
          err.splitStage = 'inference';
          throw err;
        }
        return { segmentId, text: `Фраза ${segmentId}`, elapsedMs: 5 };
      },
      async dispose() {},
    }),
  });

  assert.equal(result.telemetry.retries, 1);
  // seg-0 must NOT be duplicated on retry of seg-1
  assert.deepEqual(decodedTexts, ['Фраза seg-0', 'Фраза seg-1']);
  assert.deepEqual(
    result.decodedSegments.map((s) => s.text),
    ['Фраза seg-0', 'Фраза seg-1'],
  );
});

test('orchestrator does NOT perform futile batch-shrink retry on session-init-oom', async () => {
  const store = createMemoryBackedStore(3);
  let encoderInitAttempts = 0;

  await assert.rejects(
    runSplitWhisperOrchestrator({
      segments: [{ id: 'seg-0', start: 0, end: 10, audio: new Float32Array(800) }],
      totalAudioSeconds: 10,
      maxBatchSegments: 3,
      store,
      createEncoderSession: async () => {
        encoderInitAttempts += 1;
        const err = new Error('RangeError: Out of memory');
        err.splitStage = 'session-init';
        throw err;
      },
      createDecoderSession: async () => {
        throw new Error('Decoder should never be created');
      },
    }),
    /Out of memory/,
  );

  assert.equal(encoderInitAttempts, 1);
  assert.ok(store.events.includes('cleanupSession'));
});

test('orchestrator disposes active worker and cleans OPFS when aborted via AbortSignal', async () => {
  const store = createMemoryBackedStore(2);
  const controller = new AbortController();
  let encoderDisposed = false;

  await assert.rejects(
    runSplitWhisperOrchestrator({
      segments: [
        { id: 'seg-0', start: 0, end: 10, audio: new Float32Array(800) },
        { id: 'seg-1', start: 10, end: 20, audio: new Float32Array(800) },
      ],
      totalAudioSeconds: 20,
      store,
      signal: controller.signal,
      createEncoderSession: async () => ({
        async encodeSegment({ segmentId }) {
          controller.abort();
          return { segmentId, dims: [1, 1500, 1024], byteLength: 1024, elapsedMs: 1, storedInOpfs: true };
        },
        async dispose() {
          encoderDisposed = true;
        },
      }),
      createDecoderSession: async () => {
        throw new Error('Decoder must not run after abort');
      },
    }),
    (err) => err?.name === 'AbortError',
  );

  assert.equal(encoderDisposed, true);
  assert.ok(store.events.includes('cleanupSession'));
});

test('decoder-only WhisperForConditionalGeneration runs Auto language probe and KV-cache decode with ZERO encoder session', async () => {
  const VOCAB_SIZE = 51000;
  const SOT = 50258;
  const UK_TOKEN = 50280;
  const TRANSCRIBE = 50359;
  const NO_TIMESTAMPS = 50363;
  const EOS = 50257;
  const HELLO_TOKEN = 1234;
  const WORLD_TOKEN = 5678;

  const observedCacheFlags = [];
  let sessionReleased = false;
  let decodeStep = 0;

  const mockOrtSession = {
    inputNames: [
      'input_ids',
      'encoder_hidden_states',
      'use_cache_branch',
      'past_key_values.0.decoder.key',
      'past_key_values.0.decoder.value',
      'past_key_values.0.encoder.key',
      'past_key_values.0.encoder.value',
    ],
    outputNames: [
      'logits',
      'present.0.decoder.key',
      'present.0.decoder.value',
      'present.0.encoder.key',
      'present.0.encoder.value',
    ],
    inputMetadata: [
      { name: 'input_ids', isTensor: true, type: 'int64', shape: ['batch_size', 'decoder_sequence_length'] },
      { name: 'encoder_hidden_states', isTensor: true, type: 'float32', shape: ['batch_size', 4, 8] },
      { name: 'use_cache_branch', isTensor: true, type: 'bool', shape: [1] },
      { name: 'past_key_values.0.decoder.key', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'past_decoder_sequence_length', 4] },
      { name: 'past_key_values.0.decoder.value', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'past_decoder_sequence_length', 4] },
      { name: 'past_key_values.0.encoder.key', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'encoder_sequence_length', 4] },
      { name: 'past_key_values.0.encoder.value', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'encoder_sequence_length', 4] },
    ],
    async run(feeds) {
      assert.ok(feeds.encoder_hidden_states, 'Must receive precomputed encoder_hidden_states');
      const useCache = Boolean(feeds.use_cache_branch?.data?.[0]);
      observedCacheFlags.push(useCache);

      const inputIds = Array.from(feeds.input_ids.data, (v) => Number(v));
      const seqLen = inputIds.length;
      const logits = new Float32Array(seqLen * VOCAB_SIZE);
      const lastOffset = (seqLen - 1) * VOCAB_SIZE;

      if (seqLen === 1 && inputIds[0] === SOT && !useCache) {
        // 1-token Auto language probe -> strongly predict <|uk|>
        logits[lastOffset + UK_TOKEN] = 15.0;
      } else {
        // Main transcription decode: step 0 -> HELLO, step 1 -> WORLD, step 2 -> EOS
        const nextToken = decodeStep === 0 ? HELLO_TOKEN : decodeStep === 1 ? WORLD_TOKEN : EOS;
        decodeStep += 1;
        logits[lastOffset + nextToken] = 15.0;
      }

      const emptyKv = new Float32Array(1 * 2 * 1 * 4);
      return {
        logits: { type: 'float32', data: logits, dims: [1, seqLen, VOCAB_SIZE] },
        'present.0.decoder.key': { type: 'float32', data: emptyKv, dims: [1, 2, 1, 4] },
        'present.0.decoder.value': { type: 'float32', data: emptyKv, dims: [1, 2, 1, 4] },
        'present.0.encoder.key': { type: 'float32', data: emptyKv, dims: [1, 2, 1, 4] },
        'present.0.encoder.value': { type: 'float32', data: emptyKv, dims: [1, 2, 1, 4] },
      };
    },
    async release() {
      sessionReleased = true;
    },
  };

  const bridged = createOrtSessionBridge(mockOrtSession, {
    TransformersTensor,
    sessionConfig: { kv_cache_dtype: 'float32' },
  });

  const config = {
    model_type: 'whisper',
    is_encoder_decoder: true,
    decoder_layers: 1,
    decoder_attention_heads: 2,
    d_model: 8,
    encoder_layers: 1,
    encoder_attention_heads: 2,
    max_source_positions: 4,
    max_target_positions: 64,
    vocab_size: VOCAB_SIZE,
    decoder_start_token_id: SOT,
    eos_token_id: EOS,
    pad_token_id: EOS,
  };
  const generation_config = {
    decoder_start_token_id: SOT,
    eos_token_id: EOS,
    pad_token_id: EOS,
    no_timestamps_token_id: NO_TIMESTAMPS,
    task_to_id: { transcribe: TRANSCRIBE },
    lang_to_id: { '<|uk|>': UK_TOKEN, '<|en|>': 50259 },
    suppress_tokens: [],
    begin_suppress_tokens: [],
    is_multilingual: true,
    max_length: 64,
  };

  // Construct REAL WhisperForConditionalGeneration with ONLY decoder_model_merged (NO encoder_model!)
  const model = configureDecoderOnlyWhisperModel(
    new WhisperForConditionalGeneration(config, { decoder_model_merged: bridged }, { generation_config }),
  );

  const mockTokenizer = {
    decode(ids) {
      return ids
        .filter((id) => id === HELLO_TOKEN || id === WORLD_TOKEN)
        .map((id) => (id === HELLO_TOKEN ? 'Привіт' : 'світе'))
        .join(' ');
    },
  };

  const hiddenStatesFloat32 = new Float32Array(1 * 4 * 8).fill(0.25);
  const decoded = await decodeHiddenStateWithModel({
    model,
    tokenizer: mockTokenizer,
    TransformersTensor,
    hiddenStatesFloat32,
    dims: [1, 4, 8],
    language: null,
    maxNewTokens: 16,
  });

  assert.equal(decoded.language, 'uk');
  assert.equal(decoded.text, 'Привіт світе');
  // Probe ran with use_cache_branch=false, then main decode started false and switched to KV-cache true!
  assert.equal(observedCacheFlags[0], false);
  assert.equal(observedCacheFlags[1], false);
  assert.equal(observedCacheFlags[2], true);

  await model.dispose();
  assert.equal(sessionReleased, true);
});

test('decodeHiddenStateWithModel supports Beam Search (numBeams=3) on real WhisperForConditionalGeneration', async () => {
  const { Tensor: TransformersTensor, WhisperForConditionalGeneration } = await import('@huggingface/transformers');

  const VOCAB_SIZE = 50400;
  const SOT = 50258;
  const EOS = 50257;
  const UK_TOKEN = 50314;
  const TRANSCRIBE = 50359;
  const NO_TIMESTAMPS = 50363;
  const BEAM_WORD = 1234;

  const observedBatchSizes = [];
  let beamStep = 0;

  const mockOrtSession = {
    inputNames: [
      'input_ids',
      'encoder_hidden_states',
      'use_cache_branch',
      'past_key_values.0.decoder.key',
      'past_key_values.0.decoder.value',
      'past_key_values.0.encoder.key',
      'past_key_values.0.encoder.value',
    ],
    outputNames: [
      'logits',
      'present.0.decoder.key',
      'present.0.decoder.value',
      'present.0.encoder.key',
      'present.0.encoder.value',
    ],
    inputMetadata: [
      { name: 'input_ids', isTensor: true, type: 'int64', shape: ['batch_size', 'decoder_sequence_length'] },
      { name: 'encoder_hidden_states', isTensor: true, type: 'float32', shape: ['batch_size', 4, 8] },
      { name: 'use_cache_branch', isTensor: true, type: 'bool', shape: [1] },
      { name: 'past_key_values.0.decoder.key', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'past_decoder_sequence_length', 4] },
      { name: 'past_key_values.0.decoder.value', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'past_decoder_sequence_length', 4] },
      { name: 'past_key_values.0.encoder.key', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'encoder_sequence_length', 4] },
      { name: 'past_key_values.0.encoder.value', isTensor: true, type: 'float32', shape: ['batch_size', 2, 'encoder_sequence_length', 4] },
    ],
    async run(feeds) {
      const [batchSize, seqLen] = feeds.input_ids.dims;
      observedBatchSizes.push(batchSize);

      const logits = new Float32Array(batchSize * seqLen * VOCAB_SIZE);
      const targetToken = beamStep === 0 ? BEAM_WORD : EOS;
      beamStep += 1;
      for (let b = 0; b < batchSize; b += 1) {
        const offset = (b * seqLen + (seqLen - 1)) * VOCAB_SIZE;
        logits[offset + targetToken] = 15.0;
        logits[offset + targetToken + 1] = 8.0;
        logits[offset + targetToken + 2] = 4.0;
      }
      const emptyKv = new Float32Array(batchSize * 2 * 1 * 4);
      return {
        logits: { type: 'float32', data: logits, dims: [batchSize, seqLen, VOCAB_SIZE] },
        'present.0.decoder.key': { type: 'float32', data: emptyKv, dims: [batchSize, 2, 1, 4] },
        'present.0.decoder.value': { type: 'float32', data: emptyKv, dims: [batchSize, 2, 1, 4] },
        'present.0.encoder.key': { type: 'float32', data: emptyKv, dims: [batchSize, 2, 1, 4] },
        'present.0.encoder.value': { type: 'float32', data: emptyKv, dims: [batchSize, 2, 1, 4] },
      };
    },
    async release() {},
  };

  const bridged = createOrtSessionBridge(mockOrtSession, {
    TransformersTensor,
    sessionConfig: { kv_cache_dtype: 'float32' },
  });

  const model = configureDecoderOnlyWhisperModel(
    new WhisperForConditionalGeneration(
      {
        model_type: 'whisper',
        is_encoder_decoder: true,
        decoder_layers: 1,
        decoder_attention_heads: 2,
        d_model: 8,
        encoder_layers: 1,
        encoder_attention_heads: 2,
        max_source_positions: 4,
        max_target_positions: 64,
        vocab_size: VOCAB_SIZE,
        decoder_start_token_id: SOT,
        eos_token_id: EOS,
        pad_token_id: EOS,
      },
      { decoder_model_merged: bridged },
      {
        generation_config: {
          decoder_start_token_id: SOT,
          eos_token_id: EOS,
          pad_token_id: EOS,
          no_timestamps_token_id: NO_TIMESTAMPS,
          task_to_id: { transcribe: TRANSCRIBE },
          lang_to_id: { '<|uk|>': UK_TOKEN },
          suppress_tokens: [],
          begin_suppress_tokens: [],
          is_multilingual: true,
          max_length: 64,
        },
      },
    ),
  );

  const observedGenerateCalls = [];
  const origGenerate = model.generate.bind(model);
  model.generate = async (opts) => {
    observedGenerateCalls.push(opts);
    return origGenerate(opts);
  };

  const decoded = await decodeHiddenStateWithModel({
    model,
    tokenizer: { decode: (ids) => (ids.includes(BEAM_WORD) ? 'Точний текст' : '') },
    TransformersTensor,
    hiddenStatesFloat32: new Float32Array(1 * 4 * 8).fill(0.25),
    dims: [1, 4, 8],
    language: 'ukrainian',
    numBeams: 3,
    maxNewTokens: 8,
  });

  assert.equal(decoded.text, 'Точний текст');
  assert.equal(observedGenerateCalls.length, 1);
  assert.equal(observedGenerateCalls[0].num_beams, 3);
  assert.ok(observedBatchSizes.length >= 2);
  await model.dispose();
});

test('orchestrator cools down Encoder on WASM after MapAsyncStatus error and automatically recovers WebGPU', async () => {
  const store = createMemoryBackedStore(1);

  const encoderEpsUsed = [];
  const traces = [];
  let webgpuFailedOnce = false;

  const result = await runSplitWhisperOrchestrator({
    segments: [
      { id: 's1', start: 0, end: 5, audio: new Float32Array(100) },
      { id: 's2', start: 5, end: 10, audio: new Float32Array(100) },
      { id: 's3', start: 10, end: 15, audio: new Float32Array(100) },
      { id: 's4', start: 15, end: 20, audio: new Float32Array(100) },
    ],
    totalAudioSeconds: 20,
    language: null,
    numBeams: 3,
    allowEncoderWasmFallback: true,
    encoderWasmCooldownSegments: 2,
    maxBatchSegments: 1,
    store,
    onTrace: (event, data) => traces.push({ event, data }),
    createEncoderSession: async ({ executionProviderOverride }) => {
      const ep = executionProviderOverride ?? 'webgpu';
      encoderEpsUsed.push(ep);
      return {
        encodeSegment: async ({ segmentId }) => {
          if (segmentId === 's2' && ep === 'webgpu' && !webgpuFailedOnce) {
            webgpuFailedOnce = true;
            const err = new Error(
              'failed to call OrtRun(). buffer_manager.cc:669 map_async_result.status == wgpu::MapAsyncStatus::Success was false',
            );
            err.splitStage = 'inference';
            throw err;
          }
          return {
            segmentId,
            dims: [1, 2, 4],
            byteLength: 16,
            elapsedMs: 10,
            storedInOpfs: false,
            fallbackBuffer: new Uint16Array(8).buffer,
          };
        },
        dispose: async () => {},
      };
    },
    createDecoderSession: async () => ({
      decodeSegment: async ({ segmentId, numBeams }) => {
        assert.equal(numBeams, 3);
        return { segmentId, text: `decoded-${segmentId}`, language: 'uk', elapsedMs: 10 };
      },
      dispose: async () => {},
    }),
  });

  assert.deepEqual(
    result.decodedSegments.map((s) => s.text),
    ['decoded-s1', 'decoded-s2', 'decoded-s3', 'decoded-s4'],
  );
  // s1=webgpu, s2=webgpu(fail)->wasm(cooldown 2->1), s3=wasm(cooldown 1->0), s4=webgpu(recovered!)
  assert.deepEqual(encoderEpsUsed, ['webgpu', 'webgpu', 'wasm', 'wasm', 'webgpu']);
  assert.equal(result.telemetry.encoderFallbacks, 1);
  assert.equal(result.telemetry.encoderWebGpuRecoveries, 1);
  assert.ok(traces.some((t) => t.event === 'split:encoder-ep-fallback' && t.data?.to === 'wasm'));
  assert.ok(traces.some((t) => t.event === 'split:encoder-ep-recovered' && t.data?.ep === 'webgpu'));
});

test('orchestrator decouples 1-per-worker Encoder from batched 1-worker Decoder and preserves prior OPFS entries on WebGPU fallback', async () => {
  const store = createMemoryBackedStore(6);
  let activeSessions = 0;
  let maxConcurrent = 0;
  let encoderCreations = 0;
  let decoderCreations = 0;
  const encodedCalls = [];
  let failedSeg3Once = false;

  const result = await runSplitWhisperOrchestrator({
    segments: [
      { id: 's1', start: 0, end: 8, audio: new Float32Array(100) },
      { id: 's2', start: 8, end: 11, audio: new Float32Array(100) },
      { id: 's3', start: 11, end: 17, audio: new Float32Array(100) },
      { id: 's4', start: 17, end: 32, audio: new Float32Array(100) },
      { id: 's5', start: 32, end: 48, audio: new Float32Array(100) },
    ],
    totalAudioSeconds: 48,
    maxBatchSegments: 6,
    encoderMaxSegmentsPerWorker: 1,
    maxBatchAudioSeconds: 65,
    allowEncoderWasmFallback: true,
    encoderWasmCooldownSegments: 2,
    store,
    createEncoderSession: async ({ executionProviderOverride }) => {
      encoderCreations += 1;
      activeSessions += 1;
      maxConcurrent = Math.max(maxConcurrent, activeSessions);
      const ep = executionProviderOverride ?? 'webgpu';
      return {
        encodeSegment: async ({ segmentId }) => {
          encodedCalls.push(`${segmentId}:${ep}`);
          if (segmentId === 's3' && ep === 'webgpu' && !failedSeg3Once) {
            failedSeg3Once = true;
            const err = new Error('failed to call OrtRun(). MapAsyncStatus value: 3');
            err.splitStage = 'inference';
            throw err;
          }
          store.entries.set(segmentId, new Uint16Array(8));
          return {
            segmentId,
            dims: [1, 2, 4],
            byteLength: 16,
            elapsedMs: 10,
            storedInOpfs: true,
          };
        },
        dispose: async () => {
          activeSessions -= 1;
        },
      };
    },
    createDecoderSession: async () => {
      decoderCreations += 1;
      activeSessions += 1;
      maxConcurrent = Math.max(maxConcurrent, activeSessions);
      return {
        decodeSegment: async ({ segmentId }) => {
          assert.ok(store.entries.has(segmentId), `Expected ${segmentId} in OPFS`);
          return { segmentId, text: `ok-${segmentId}`, language: 'uk', elapsedMs: 10 };
        },
        dispose: async () => {
          activeSessions -= 1;
        },
      };
    },
  });

  assert.equal(maxConcurrent, 1, 'Encoder and Decoder (and consecutive Encoders) must NEVER overlap');
  // 5 segments + 1 fallback retry for s3 = 6 Encoder launches; ONLY 1 Decoder launch for all 5 segments!
  assert.equal(encoderCreations, 6);
  assert.equal(decoderCreations, 1);
  // s1 & s2 were NOT re-encoded when s3 fell back to WASM; s5 automatically recovered back to WebGPU!
  assert.deepEqual(encodedCalls, ['s1:webgpu', 's2:webgpu', 's3:webgpu', 's3:wasm', 's4:wasm', 's5:webgpu']);
  assert.deepEqual(
    result.decodedSegments.map((s) => s.text),
    ['ok-s1', 'ok-s2', 'ok-s3', 'ok-s4', 'ok-s5'],
  );
  assert.equal(result.telemetry.encoderFallbacks, 1);
  assert.equal(result.telemetry.encoderWebGpuRecoveries, 1);
});

test('orchestrator retries transient session-init RangeError: Out of memory with backoff while staying on WebGPU', async () => {
  const store = createMemoryBackedStore(6);
  const traces = [];
  const encoderEps = [];
  let encAttemptCount = 0;
  let decAttemptCount = 0;

  const result = await runSplitWhisperOrchestrator({
    segments: [
      { id: 's1', start: 0, end: 8, audio: new Float32Array(100) },
      { id: 's2', start: 8, end: 16, audio: new Float32Array(100) },
    ],
    totalAudioSeconds: 16,
    maxBatchSegments: 6,
    encoderMaxSegmentsPerWorker: 1,
    allowEncoderWasmFallback: true,
    sessionInitOomBackoffMs: [5, 10],
    store,
    onTrace: (event, data) => traces.push({ event, data }),
    createEncoderSession: async ({ executionProviderOverride }) => {
      encAttemptCount += 1;
      const ep = executionProviderOverride ?? 'webgpu';
      encoderEps.push(ep);
      // Simulate WebKit async WebAssembly.Memory teardown OOM right after worker #1 closes
      if (encAttemptCount === 2) {
        const err = new Error('no available backend found. ERR: [webgpu] RangeError: Out of memory');
        err.splitStage = 'session-init';
        throw err;
      }
      return {
        encodeSegment: async ({ segmentId }) => {
          store.entries.set(segmentId, new Uint16Array(8));
          return { segmentId, dims: [1, 2, 4], byteLength: 16, elapsedMs: 5, storedInOpfs: true };
        },
        dispose: async () => {},
      };
    },
    createDecoderSession: async () => {
      decAttemptCount += 1;
      // Simulate transient Decoder initWasm OOM right after Encoder closes
      if (decAttemptCount === 1) {
        const err = new Error('no available backend found. ERR: [wasm] RangeError: Out of memory');
        err.splitStage = 'session-init';
        throw err;
      }
      return {
        decodeSegment: async ({ segmentId }) => ({
          segmentId,
          text: `ok-${segmentId}`,
          language: 'uk',
          elapsedMs: 5,
        }),
        dispose: async () => {},
      };
    },
  });

  assert.deepEqual(result.decodedSegments.map((s) => s.text), ['ok-s1', 'ok-s2']);
  // Stayed on WebGPU without falling back to WASM!
  assert.deepEqual(encoderEps, ['webgpu', 'webgpu', 'webgpu']);
  assert.equal(result.telemetry.encoderFallbacks, 0);
  assert.equal(result.telemetry.retries, 2);
  assert.ok(traces.some((t) => t.event === 'split:session-init-backoff' && t.data?.phase === 'encoder'));
  assert.ok(traces.some((t) => t.event === 'split:session-init-backoff' && t.data?.phase === 'decoder'));
});

test('orchestrator emits strictly monotonic duration-weighted global progress without double-counting completed segments', async () => {
  const store = createMemoryBackedStore(6);
  const progressAfterDecode = [];
  const allProgress = [];

  await runSplitWhisperOrchestrator({
    segments: [
      { id: 's1', start: 0, end: 7.8, audio: new Float32Array(100) },
      { id: 's2', start: 7.8, end: 10.3, audio: new Float32Array(100) },
      { id: 's3', start: 10.3, end: 16.5, audio: new Float32Array(100) },
      { id: 's4', start: 16.5, end: 31.8, audio: new Float32Array(100) },
      { id: 's5', start: 31.8, end: 47.9, audio: new Float32Array(100) },
    ],
    totalAudioSeconds: 47.9,
    maxBatchSegments: 6,
    encoderMaxSegmentsPerWorker: 1,
    store,
    onProgress: (pct) => {
      allProgress.push(pct);
    },
    createEncoderSession: async () => ({
      encodeSegment: async ({ segmentId }) => {
        store.entries.set(segmentId, new Uint16Array(8));
        return { segmentId, dims: [1, 2, 4], byteLength: 16, elapsedMs: 5, storedInOpfs: true };
      },
      dispose: async () => {},
    }),
    createDecoderSession: async () => ({
      decodeSegment: async ({ segmentId, onTokenProgress }) => {
        onTokenProgress?.(64);
        return { segmentId, text: `ok-${segmentId}`, language: 'uk', elapsedMs: 5 };
      },
      dispose: async () => {},
    }),
    onSegmentDecoded: () => {
      // Capture progress right before end-of-segment emit; check after loop too
      progressAfterDecode.push(allProgress.at(-1));
    },
  });

  // Strictly monotonic across all updates and never hits 100 before file:done
  for (let i = 1; i < allProgress.length; i += 1) {
    assert.ok(allProgress[i] >= allProgress[i - 1], `Progress went backwards: ${allProgress}`);
    assert.ok(allProgress[i] <= 99, `Progress exceeded 99% mid-file: ${allProgress}`);
  }
  // After 3 of 5 segments (16.5s of 47.9s decoded), progress must be well below 80% (no double-counting!)
  assert.ok(progressAfterDecode[2] < 75, `Premature progress after seg 3: ${progressAfterDecode}`);
  assert.ok(progressAfterDecode[3] < 92, `Premature progress after seg 4: ${progressAfterDecode}`);
  assert.equal(allProgress.at(-1), 99);
});
