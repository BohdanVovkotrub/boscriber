/**
 * Selects quantized model weights for the active backend.
 * Uses the lighter fp16 WebGPU profile when the adapter supports `shader-f16`.
 */
export function selectModelDtype(
  device,
  wasmDtype,
  webgpuDtype,
  { hasShaderF16 = false, webgpuFp16Dtype } = {},
) {
  if (device !== 'webgpu') return wasmDtype;
  if (hasShaderF16 && webgpuFp16Dtype) return webgpuFp16Dtype;
  return webgpuDtype;
}

/**
 * Returns memory-conservative ONNX Runtime session options for WASM and iOS
 * environments to avoid memory-arena spikes inside WebKit's tab RAM ceiling.
 */
export function buildOnnxSessionOptions(device, { isIos = false } = {}) {
  if (device === 'wasm' || isIos) {
    return {
      enableCpuMemArena: false,
      enableMemPattern: false,
    };
  }
  return undefined;
}

/**
 * Memory-hardened ONNX Runtime session options exclusively for Split Whisper workers.
 * Disables weight prepacking and full graph optimization on iOS (both WASM and WebGPU
 * JSEP graph parsing) to cut `InferenceSession.create()` peak RAM spikes inside WebKit.
 */
export function buildSplitOnnxSessionOptions(device, { isIos = false } = {}) {
  const base = buildOnnxSessionOptions(device, { isIos }) ?? {};
  if (isIos) {
    return {
      ...base,
      // WebGPU benefits from full operator fusion ('all') to stay well below Safari's ~3.3s Metal
      // command-buffer watchdog; WASM keeps 'basic' to cap peak RAM during session creation.
      graphOptimizationLevel: device === 'webgpu' ? 'all' : 'basic',
      extra: {
        session: {
          disable_prepacking: '1',
          set_denormal_as_zero: '1',
        },
      },
    };
  }
  return base;
}

/**
 * Builds the `executionProviders` list for Split Whisper workers.
 * Keeps WebGPU's default bucketed buffer cache intact on iOS Safari so tiny
 * storage/uniform tensors stay aligned to >= 64 bytes (avoiding WebGPU
 * validation error `buffer length(1) < required bufferSize(4)`).
 */
export function buildSplitExecutionProviders(device) {
  return [device === 'webgpu' ? 'webgpu' : 'wasm'];
}
