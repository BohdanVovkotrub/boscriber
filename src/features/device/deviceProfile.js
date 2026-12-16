import { isIosDevice } from '../transcription/inferenceDevice.js';

/** Detects Android user agents (excluding iOS). */
export function isAndroidDevice(nav = globalThis.navigator) {
  if (!nav || typeof nav !== 'object') return false;
  const userAgent = typeof nav.userAgent === 'string' ? nav.userAgent : '';
  return /Android/i.test(userAgent) && !isIosDevice(nav);
}

/**
 * Probes platform, memory tier, WebGPU capabilities/limits, and microphone
 * availability on page startup so UI options and Live VAD defaults adapt
 * automatically to each device.
 */
export async function detectDeviceProfile({
  nav = globalThis.navigator,
  gpu = globalThis.navigator?.gpu,
  isSecureContext = typeof globalThis.isSecureContext === 'boolean' ? globalThis.isSecureContext : false,
} = {}) {
  const ios = isIosDevice(nav);
  const android = !ios && isAndroidDevice(nav);
  const platform = ios ? 'ios' : android ? 'android' : 'desktop';

  const rawMemory = nav && typeof nav === 'object' && 'deviceMemory' in nav ? Number(nav.deviceMemory) : NaN;
  const deviceMemoryGb = Number.isFinite(rawMemory) && rawMemory > 0 ? rawMemory : null;

  const rawCores = nav && typeof nav === 'object' && 'hardwareConcurrency' in nav ? Number(nav.hardwareConcurrency) : NaN;
  const hardwareConcurrency = Number.isFinite(rawCores) && rawCores > 0 ? rawCores : null;

  const webgpu = await probeWebGpuLimits(gpu);
  const canUseMicrophone = Boolean(
    isSecureContext && nav && typeof nav === 'object' && nav.mediaDevices && typeof nav.mediaDevices.getUserMedia === 'function',
  );

  const memoryTier =
    platform === 'ios' || (platform === 'android' && deviceMemoryGb !== null && deviceMemoryGb <= 4)
      ? 'constrained'
      : platform === 'android'
        ? 'standard'
        : 'desktop';

  const availableDevicePreferences = webgpu.available ? ['auto', 'webgpu', 'wasm'] : ['auto', 'wasm'];
  const defaultLiveVadEngine = memoryTier === 'constrained' ? 'energy' : 'silero';

  return {
    platform,
    deviceMemoryGb,
    hardwareConcurrency,
    webgpu,
    canUseMicrophone,
    memoryTier,
    availableDevicePreferences,
    defaultLiveVadEngine,
    summaryLabel: formatDeviceProfileSummary({ platform, deviceMemoryGb, webgpu, memoryTier }),
  };
}

/** Returns true when a desktop-oriented model may exceed memory on a mobile device. */
export function isModelRiskyForProfile(model, profile) {
  if (!model || !profile) return false;
  return profile.platform !== 'desktop' && model.recommendedDevice === 'desktop';
}

async function probeWebGpuLimits(gpu) {
  if (!gpu || typeof gpu.requestAdapter !== 'function') {
    return {
      available: false,
      hasShaderF16: false,
      maxBufferSize: null,
      maxStorageBufferBindingSize: null,
    };
  }
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      return {
        available: false,
        hasShaderF16: false,
        maxBufferSize: null,
        maxStorageBufferBindingSize: null,
      };
    }
    const hasShaderF16 = Boolean(
      adapter.features && typeof adapter.features.has === 'function' && adapter.features.has('shader-f16'),
    );
    const maxBufferSize =
      Number.isFinite(adapter.limits?.maxBufferSize) ? Number(adapter.limits.maxBufferSize) : null;
    const maxStorageBufferBindingSize =
      Number.isFinite(adapter.limits?.maxStorageBufferBindingSize)
        ? Number(adapter.limits.maxStorageBufferBindingSize)
        : null;
    return {
      available: true,
      hasShaderF16,
      maxBufferSize,
      maxStorageBufferBindingSize,
    };
  } catch {
    return {
      available: false,
      hasShaderF16: false,
      maxBufferSize: null,
      maxStorageBufferBindingSize: null,
    };
  }
}

function formatDeviceProfileSummary({ platform, deviceMemoryGb, webgpu, memoryTier }) {
  const parts = [];
  if (platform === 'ios') parts.push('iPhone / iPad (iOS)');
  else if (platform === 'android') parts.push('Android');
  else parts.push('ПК');

  if (deviceMemoryGb !== null) {
    parts.push(`~${deviceMemoryGb} ГБ RAM`);
  }
  if (webgpu.available) {
    parts.push(webgpu.hasShaderF16 ? 'WebGPU fp16' : 'WebGPU');
  } else {
    parts.push('WASM/CPU');
  }
  if (memoryTier === 'constrained') {
    parts.push('режим економії RAM');
  }
  return parts.join(' · ');
}
