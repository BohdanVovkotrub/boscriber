import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildOnnxSessionOptions,
  buildSplitExecutionProviders,
  buildSplitOnnxSessionOptions,
  selectModelDtype,
} from '../src/features/transcription/modelDtype.js';

test('selects q8 weights for WASM inference', () => {
  const webgpuDtype = { encoder_model: 'fp32', decoder_model_merged: 'q4' };
  const webgpuFp16Dtype = { encoder_model: 'fp16', decoder_model_merged: 'fp16' };
  assert.equal(selectModelDtype('wasm', 'q8', webgpuDtype, { hasShaderF16: true, webgpuFp16Dtype }), 'q8');
});

test('selects the per-component WebGPU weight profile and upgrades to fp16 when shader-f16 is supported', () => {
  const webgpuDtype = { encoder_model: 'fp32', decoder_model_merged: 'q4' };
  const webgpuFp16Dtype = { encoder_model: 'fp16', decoder_model_merged: 'fp16' };

  assert.equal(selectModelDtype('webgpu', 'q8', webgpuDtype), webgpuDtype);
  assert.equal(
    selectModelDtype('webgpu', 'q8', webgpuDtype, { hasShaderF16: false, webgpuFp16Dtype }),
    webgpuDtype,
  );
  assert.equal(
    selectModelDtype('webgpu', 'q8', webgpuDtype, { hasShaderF16: true, webgpuFp16Dtype }),
    webgpuFp16Dtype,
  );
});

test('builds low-memory ONNX session options for WASM and iOS environments', () => {
  assert.deepEqual(buildOnnxSessionOptions('wasm', { isIos: false }), {
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  assert.deepEqual(buildOnnxSessionOptions('webgpu', { isIos: true }), {
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
  assert.equal(buildOnnxSessionOptions('webgpu', { isIos: false }), undefined);
});

test('builds memory-hardened Split ONNX options: basic graph opt for WASM, full fusion (all) for WebGPU on iOS', () => {
  const expectedIosWasm = {
    enableCpuMemArena: false,
    enableMemPattern: false,
    graphOptimizationLevel: 'basic',
    extra: {
      session: {
        disable_prepacking: '1',
        set_denormal_as_zero: '1',
      },
    },
  };
  const expectedIosWebGpu = {
    ...expectedIosWasm,
    graphOptimizationLevel: 'all',
  };
  assert.deepEqual(buildSplitOnnxSessionOptions('wasm', { isIos: true }), expectedIosWasm);
  assert.deepEqual(buildSplitOnnxSessionOptions('webgpu', { isIos: true }), expectedIosWebGpu);
  assert.deepEqual(buildSplitOnnxSessionOptions('wasm', { isIos: false }), {
    enableCpuMemArena: false,
    enableMemPattern: false,
  });
});

test('keeps default aligned WebGPU buffer cache on iOS Split workers', () => {
  assert.deepEqual(buildSplitExecutionProviders('webgpu', { isIos: true }), ['webgpu']);
  assert.deepEqual(buildSplitExecutionProviders('webgpu', { isIos: false }), ['webgpu']);
  assert.deepEqual(buildSplitExecutionProviders('wasm', { isIos: true }), ['wasm']);
});
