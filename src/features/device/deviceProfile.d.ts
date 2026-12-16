import type { DevicePreference, WebGpuLike } from '../transcription/inferenceDevice';

export type DevicePlatform = 'ios' | 'android' | 'desktop';
export type MemoryTier = 'constrained' | 'standard' | 'desktop';
export type LiveVadEngine = 'silero' | 'energy';
export type LiveVadPreference = 'auto' | 'silero' | 'energy';

export interface WebGpuProfile {
  available: boolean;
  hasShaderF16: boolean;
  maxBufferSize: number | null;
  maxStorageBufferBindingSize: number | null;
}

export interface DeviceProfile {
  platform: DevicePlatform;
  deviceMemoryGb: number | null;
  hardwareConcurrency: number | null;
  webgpu: WebGpuProfile;
  canUseMicrophone: boolean;
  memoryTier: MemoryTier;
  availableDevicePreferences: DevicePreference[];
  defaultLiveVadEngine: LiveVadEngine;
  summaryLabel: string;
}

export function isAndroidDevice(nav?: { userAgent?: string; platform?: string; maxTouchPoints?: number } | null): boolean;

export function detectDeviceProfile(options?: {
  nav?: {
    userAgent?: string;
    platform?: string;
    maxTouchPoints?: number;
    deviceMemory?: number;
    hardwareConcurrency?: number;
    mediaDevices?: { getUserMedia?: unknown };
  } | null;
  gpu?: WebGpuLike | null;
  isSecureContext?: boolean;
}): Promise<DeviceProfile>;

export function isModelRiskyForProfile(
  model: { recommendedDevice: 'mobile' | 'desktop' } | null | undefined,
  profile: DeviceProfile | null | undefined,
): boolean;
