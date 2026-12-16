import type { DeviceProfile, LiveVadPreference } from '../device/deviceProfile';
import type { DevicePreference } from '../transcription/inferenceDevice';

export const USER_PREFERENCES_STORAGE_KEY: string;

export type DecodingQuality = 'standard' | 'accurate';
export type LiveEnginePreference = 'whisper' | 'system';

export interface UserPreferences {
  modelId?: string;
  languageId?: string;
  devicePreference?: DevicePreference;
  liveVadPreference?: LiveVadPreference;
  decodingQuality?: DecodingQuality;
  liveEngine?: LiveEnginePreference;
  systemSpeechNoticeAccepted?: boolean;
}

export function loadUserPreferences(storage?: Pick<Storage, 'getItem'> | null): UserPreferences;
export function saveUserPreferences(
  partial: Partial<UserPreferences>,
  storage?: Pick<Storage, 'getItem' | 'setItem'> | null,
): boolean;
export function resolveInitialModelId(options?: {
  savedModelId?: string;
  catalogModels?: Array<{ id: string }>;
  defaultModelId?: string;
  deviceProfile?: DeviceProfile | null;
}): string;
export function isLowAccuracyModel(modelId?: string | null): boolean;
export function resolveNumBeams(decodingQuality?: DecodingQuality | string | null): number;
