/** Detects iPhone, iPad, and iPod (including iPadOS Safari reporting Macintosh + touch). */
export function isIosDevice(nav = globalThis.navigator) {
  if (!nav || typeof nav !== 'object') return false;
  const userAgent = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  if (/iPhone|iPad|iPod/i.test(userAgent)) return true;
  const platform = typeof nav.platform === 'string' ? nav.platform : '';
  const maxTouchPoints = typeof nav.maxTouchPoints === 'number' ? nav.maxTouchPoints : 0;
  return platform === 'MacIntel' && maxTouchPoints > 1;
}

/** Probes WebGPU adapter availability and `shader-f16` support in a single call. */
export async function probeWebGpuCapabilities(gpu = globalThis.navigator?.gpu) {
  if (!gpu || typeof gpu.requestAdapter !== 'function') {
    return { available: false, hasShaderF16: false };
  }
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return { available: false, hasShaderF16: false };
    const hasShaderF16 = Boolean(adapter.features && typeof adapter.features.has === 'function' && adapter.features.has('shader-f16'));
    return { available: true, hasShaderF16 };
  } catch {
    return { available: false, hasShaderF16: false };
  }
}

/**
 * Resolves inference device order and WebGPU f16 support.
 * Variant A: in Auto mode, iOS defaults to lightweight WASM q8 to stay inside
 * WebKit's per-tab Jetsam memory limit; desktop Auto prefers WebGPU.
 * Explicit `'webgpu'` or `'wasm'` always overrides the Auto heuristic.
 */
export async function resolveInferencePlan(
  gpu = globalThis.navigator?.gpu,
  { preference = 'auto', isIos = isIosDevice() } = {},
) {
  if (preference === 'wasm') {
    return { devices: ['wasm'], hasShaderF16: false, isIos };
  }

  if (preference === 'auto' && isIos) {
    return { devices: ['wasm'], hasShaderF16: false, isIos };
  }

  const capabilities = await probeWebGpuCapabilities(gpu);
  return {
    devices: capabilities.available ? ['webgpu', 'wasm'] : ['wasm'],
    hasShaderF16: capabilities.hasShaderF16,
    isIos,
  };
}

export async function chooseInferenceDevices(
  gpu = globalThis.navigator?.gpu,
  options = {},
) {
  const plan = await resolveInferencePlan(gpu, options);
  return plan.devices;
}
