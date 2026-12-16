import type { LanguageOption, ModelOption } from './modelCatalog';
import type { DevicePreference } from '../transcription/inferenceDevice';

export const APPLE_SYSTEM_MODEL_ID: 'apple-system-speech';
export const APPLE_SYSTEM_MODEL_LABEL: string;
export const MWEX_ENGINE_NAME: 'MWEX';

export type ComputeModeId = 'auto' | 'mwex-gpu' | 'webgpu' | 'wasm' | 'system-apple';
export type EffectiveComputeId = 'mwex-gpu' | 'webgpu' | 'wasm' | 'system-apple' | 'unavailable';

export interface CapabilityOption<T extends string = string> {
  id: T;
  label: string;
  enabled: boolean;
}

export interface ModelCapabilities {
  isAppleSystem: boolean;
  desktopOnlyOnMobile: boolean;
  mobileOnnxSupported: boolean;
  computeOptions: Array<CapabilityOption<ComputeModeId>>;
  effectiveCompute: EffectiveComputeId;
  isMwexActive: boolean;
  isOnnxActive: boolean;
  supportsFile: boolean;
  supportsLive: boolean;
  supportsAutoLanguage: boolean;
  supportedLanguageIds: string[] | null;
  analysisDepthOptions: Array<CapabilityOption<'standard' | 'accurate'>>;
  vadOptions: Array<CapabilityOption<'auto' | 'energy' | 'silero' | 'system-apple'>>;
}

export function isAppleSystemModelId(modelId: string | null | undefined): boolean;

export function resolveModelCapabilities(input: {
  model?: ModelOption | null;
  modelId?: string;
  platform?: 'ios' | 'android' | 'desktop';
  webgpuAvailable?: boolean;
  systemSpeechSupported?: boolean;
  devicePreference?: DevicePreference | 'system-apple';
}): ModelCapabilities;

export function formatModelListOptionLabel(input?: {
  label?: string;
  cached?: boolean;
  desktopOnly?: boolean;
  isAppleSystem?: boolean;
  systemSpeechSupported?: boolean;
}): string;

export function filterLanguagesForModel(
  languages: LanguageOption[],
  capabilities: ModelCapabilities | null,
): LanguageOption[];
