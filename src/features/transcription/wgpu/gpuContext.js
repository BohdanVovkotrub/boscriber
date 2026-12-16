/**
 * WebGPU execution context, M1 adapter/device limits diagnostics,
 * lazy/phased pipeline compilation, and controlled device.lost recovery.
 *
 * Implements critical Safari WebKit invariants:
 * - Requests requiredLimits up to adapter capabilities (never blindly assumes 32 KiB)
 * - Auto-selects 16x32 register-O_i FlashAttention fallback when workgroup storage < 28,672 B
 * - Checks actual storage binding limit against maxKernelStorageBindings (Errata C3: >= 5)
 * - Tracks explicitDestroyByApp to distinguish intentional shutdown from WebKit's
 *   reason === 'destroyed' crash bug on GPUProcess watchdog/Jetsam.
 */

export const MAX_KERNEL_STORAGE_BINDINGS = 5;
export const WORKGROUP_BYTES_32X32_THRESHOLD = 28672; // 24.25 KiB needed + headroom
export const WORKGROUP_BYTES_16X32_REQUIRED = 12544; // 12.25 KiB (< 16 KiB W3C minimum)

export function evaluateAdapterDiagnostics(adapterLimits, featuresList, preferredAttention = 'auto') {
  const features = new Set(featuresList ?? []);
  const hasShaderF16 = features.has('shader-f16');
  const hasSubgroups = features.has('subgroups');
  const hasTimestampQuery = features.has('timestamp-query');

  const maxWorkgroupStorage = Number(adapterLimits?.maxComputeWorkgroupStorageSize ?? 16384);
  const maxStorageBuffers = Number(adapterLimits?.maxStorageBuffersPerShaderStage ?? 8);
  const maxBufferSize = Number(adapterLimits?.maxBufferSize ?? 268435456);
  const maxStorageBindingSize = Number(adapterLimits?.maxStorageBufferBindingSize ?? 134217728);
  const minStorageAlign = Number(adapterLimits?.minStorageBufferOffsetAlignment ?? 256);
  const minUniformAlign = Number(adapterLimits?.minUniformBufferOffsetAlignment ?? 256);

  let selectedAttentionProfile = '16x32';
  if (preferredAttention === '32x32') {
    selectedAttentionProfile = maxWorkgroupStorage >= WORKGROUP_BYTES_32X32_THRESHOLD ? '32x32' : '16x32';
  } else if (preferredAttention === '16x32') {
    selectedAttentionProfile = '16x32';
  } else {
    selectedAttentionProfile = maxWorkgroupStorage >= WORKGROUP_BYTES_32X32_THRESHOLD ? '32x32' : '16x32';
  }

  const m1Checks = {
    storageBindingsOk: maxStorageBuffers >= MAX_KERNEL_STORAGE_BINDINGS,
    workgroupStorage16kOk: maxWorkgroupStorage >= WORKGROUP_BYTES_16X32_REQUIRED,
    workgroupStorage32kOk: maxWorkgroupStorage >= WORKGROUP_BYTES_32X32_THRESHOLD,
    alignment256Ok: minStorageAlign <= 256 && minUniformAlign <= 256,
    shaderF16Available: hasShaderF16,
  };

  return {
    hasShaderF16,
    hasSubgroups,
    hasTimestampQuery,
    selectedAttentionProfile,
    limits: {
      maxComputeWorkgroupStorageSize: maxWorkgroupStorage,
      maxStorageBuffersPerShaderStage: maxStorageBuffers,
      maxBufferSize,
      maxStorageBufferBindingSize: maxStorageBindingSize,
      minStorageBufferOffsetAlignment: minStorageAlign,
      minUniformBufferOffsetAlignment: minUniformAlign,
    },
    m1Checks,
    m1Pass: m1Checks.storageBindingsOk && m1Checks.workgroupStorage16kOk && m1Checks.alignment256Ok,
  };
}

export class WhisperWebGpuContext {
  constructor(options = {}) {
    this.options = options;
    this.adapter = null;
    this.device = null;
    this.diagnostics = null;
    this.useF16 = false;
    this.explicitDestroyByApp = false;
    this.deviceLostCount = 0;
    this.pipelines = new Map();
    this.trackedBuffers = new Set();
    this.onDeviceLostCallback = options.onDeviceLost ?? null;
  }

  async init() {
    if (typeof navigator === 'undefined' || !navigator.gpu) {
      throw new Error('WebGPU (navigator.gpu) is not available in this environment');
    }

    const adapter = await navigator.gpu.requestAdapter({
      powerPreference: this.options.powerPreference ?? 'high-performance',
    });
    if (!adapter) {
      throw new Error('WebGPU requestAdapter() returned null');
    }

    const adapterFeatures = Array.from(adapter.features);
    const diagBefore = evaluateAdapterDiagnostics(
      adapter.limits,
      adapterFeatures,
      this.options.attentionProfile ?? 'auto',
    );

    const requiredFeatures = [];
    const wantF16 = this.options.preferShaderF16 !== false;
    if (wantF16 && diagBefore.hasShaderF16) {
      requiredFeatures.push('shader-f16');
    }

    // Negotiate higher workgroup storage & buffer sizes within adapter bounds
    const requiredLimits = {
      maxComputeWorkgroupStorageSize: Math.min(32768, adapter.limits.maxComputeWorkgroupStorageSize),
      maxStorageBuffersPerShaderStage: Math.min(8, adapter.limits.maxStorageBuffersPerShaderStage),
      maxBufferSize: Math.min(268435456, adapter.limits.maxBufferSize),
      maxStorageBufferBindingSize: Math.min(268435456, adapter.limits.maxStorageBufferBindingSize),
    };

    const device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits,
    });

    this.adapter = adapter;
    this.device = device;
    this.explicitDestroyByApp = false;
    this.useF16 = device.features.has('shader-f16');
    this.diagnostics = evaluateAdapterDiagnostics(
      device.limits,
      Array.from(device.features),
      this.options.attentionProfile ?? 'auto',
    );

    // Controlled device.lost handling (guards against WebKit reason === 'destroyed' bug)
    device.lost.then((info) => {
      if (this.explicitDestroyByApp) return;
      this.deviceLostCount += 1;
      this.pipelines.clear();
      this.releaseAllBuffers();
      if (typeof this.onDeviceLostCallback === 'function') {
        this.onDeviceLostCallback({
          reason: info?.reason ?? 'unknown',
          message: info?.message ?? '',
          unexpected: true,
          deviceLostCount: this.deviceLostCount,
        });
      }
    });

    return this.diagnostics;
  }

  /**
   * Registers a GPUBuffer for deterministic cleanup on shutdown or device.lost recovery.
   */
  createTrackedBuffer(descriptor) {
    if (!this.device) throw new Error('GPUDevice not initialized');
    const buf = this.device.createBuffer(descriptor);
    this.trackedBuffers.add(buf);
    return buf;
  }

  destroyTrackedBuffer(buf) {
    if (!buf) return;
    this.trackedBuffers.delete(buf);
    try {
      buf.destroy();
    } catch {
      // Ignore already-destroyed buffers during recovery
    }
  }

  releaseAllBuffers() {
    for (const buf of this.trackedBuffers) {
      try {
        buf.destroy();
      } catch {
        // Ignore
      }
    }
    this.trackedBuffers.clear();
  }

  /**
   * Lazy/phased async compute pipeline compilation (Errata C5: avoid cold compilation storm).
   */
  async getOrCompilePipeline(key, wgslCode, entryPoint = 'main') {
    if (!this.device) throw new Error('GPUDevice not initialized');
    const existing = this.pipelines.get(key);
    if (existing) return existing;

    const module = this.device.createShaderModule({
      label: `whisper-${key}`,
      code: wgslCode,
    });

    if (typeof module.getCompilationInfo === 'function') {
      const info = await module.getCompilationInfo();
      const errors = info.messages.filter((m) => m.type === 'error');
      if (errors.length > 0) {
        const summary = errors
          .map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`)
          .join('; ');
        throw new Error(`WGSL compilation failed for "${key}": ${summary}`);
      }
    }

    const pipeline = await this.device.createComputePipelineAsync({
      label: `whisper-pipe-${key}`,
      layout: 'auto',
      compute: { module, entryPoint },
    });
    this.pipelines.set(key, pipeline);
    return pipeline;
  }

  /**
   * Controlled recovery after unexpected device.lost: waits backoff, releases old state, re-inits.
   * Pipelines remain lazy (never aggressively recompiled all at once).
   */
  async recoverAfterDeviceLost(backoffMs = 400) {
    this.pipelines.clear();
    this.releaseAllBuffers();
    if (backoffMs > 0) {
      await new Promise((r) => setTimeout(r, backoffMs));
    }
    return this.init();
  }

  destroy() {
    this.explicitDestroyByApp = true;
    this.pipelines.clear();
    this.releaseAllBuffers();
    if (this.device) {
      try {
        this.device.destroy();
      } catch {
        // Ignore
      }
      this.device = null;
    }
    this.adapter = null;
  }
}
