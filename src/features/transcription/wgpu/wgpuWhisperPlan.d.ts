import type { ModelOption } from '../../models/modelCatalog';
import type { DevicePreference } from '../inferenceDevice';

export function shouldUseWgpuWhisperRunner(input: {
  model: ModelOption | null | undefined;
  platform: 'ios' | 'android' | 'desktop';
  mode: 'file' | 'rec' | 'live';
  devicePreference?: DevicePreference;
  webgpuAvailable: boolean;
}): boolean;
