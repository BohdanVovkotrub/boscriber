export type InferenceDevice = 'webgpu' | 'wasm';
export type DevicePreference = 'auto' | 'mwex-gpu' | 'webgpu' | 'wasm';

export interface InferencePlan {
  devices: InferenceDevice[];
  hasShaderF16: boolean;
  isIos: boolean;
}

export type WebGpuAdapterLike = {
  features?: { has?: (feature: string) => boolean };
};

export type WebGpuLike = {
  requestAdapter: () => Promise<WebGpuAdapterLike | null>;
};

export function isIosDevice(nav?: { userAgent?: string; platform?: string; maxTouchPoints?: number } | null): boolean;

export function probeWebGpuCapabilities(
  gpu?: WebGpuLike | null,
): Promise<{ available: boolean; hasShaderF16: boolean }>;

export function resolveInferencePlan(
  gpu?: WebGpuLike | null,
  options?: { preference?: DevicePreference; isIos?: boolean },
): Promise<InferencePlan>;

export function chooseInferenceDevices(
  gpu?: WebGpuLike | null,
  options?: { preference?: DevicePreference; isIos?: boolean },
): Promise<InferenceDevice[]>;
