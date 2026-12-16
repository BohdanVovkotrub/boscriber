/**
 * Pure routing planner for MWEX (Mobile Whisper EXecution) Zero-ONNX WebGPU engine.
 *
 * - Explicit 'mwex-gpu': runs MWEX on any supported platform (iOS, Android, Desktop) with WebGPU.
 * - Explicit 'webgpu' or 'wasm': routes to ONNX Runtime (when user chooses ONNX on Desktop).
 * - 'auto': automatically selects MWEX on iOS/Android for models with wgpuProfile (file mode),
 *   while Desktop 'auto' stays on ONNX WebGPU (supporting both Files & Live) unless user selects MWEX.
 */

export function shouldUseWgpuWhisperRunner({
  model,
  platform,
  mode,
  devicePreference = 'auto',
  webgpuAvailable,
}) {
  if (!model?.wgpuProfile) return false;
  if (mode !== 'file') return false;
  if (!webgpuAvailable) return false;
  const platforms = Array.isArray(model.wgpuProfile.platforms) ? model.wgpuProfile.platforms : [];
  if (!platforms.includes(platform)) return false;
  if (devicePreference === 'mwex-gpu') return true;
  if (devicePreference === 'webgpu' || devicePreference === 'wasm') return false;
  // 'auto': automatically use MWEX on mobile (iOS/Android) where ONNX Large-v3 Turbo OOMs
  return platform !== 'desktop';
}
