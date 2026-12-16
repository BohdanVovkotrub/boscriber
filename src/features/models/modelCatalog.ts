export interface LanguageOption {
  id: string;
  label: string;
  pipelineValue: string | null;
}

export type WhisperDtype = 'q8' | 'int8' | 'uint8' | 'fp32' | 'fp16' | 'q4' | 'q4f16';
export type WhisperDtypeConfig = WhisperDtype | Record<string, WhisperDtype>;

export interface SplitMobileProfile {
  platforms: Array<'ios' | 'android' | 'desktop'>;
  executionProvider: 'wasm' | 'webgpu';
  encoderExecutionProvider?: 'wasm' | 'webgpu';
  decoderExecutionProvider?: 'wasm' | 'webgpu';
  maxBatchSegments?: number;
  requireExplicitWebGpuPreference?: boolean;
  encoderArtifact: string;
  encoderDtype: WhisperDtype;
  encoderBytes?: number;
  decoderArtifact: string;
  decoderDtype: WhisperDtype;
  decoderBytes?: number;
  maxSingleArtifactBytes: number;
  numMelBins: number;
  hiddenSize: number;
  maxSourcePositions: number;
}

export interface WgpuModelProfile {
  platforms: Array<'ios' | 'android' | 'desktop'>;
  modelId: string;
  baseUrl: string;
  encoderBytes?: number;
  staticBytes?: number;
}

export interface ModelOption {
  id: string;
  label: string;
  repository: string;
  sourceUrl?: string;
  supportedLanguages?: string[];
  recommendedDevice: 'mobile' | 'desktop';
  wasmDtype: WhisperDtypeConfig;
  webgpuDtype: Record<string, WhisperDtype>;
  webgpuFp16Dtype?: Record<string, WhisperDtype>;
  splitMobileProfile?: SplitMobileProfile;
  wgpuProfile?: WgpuModelProfile;
}

export interface ModelCatalog {
  defaultModelId: string;
  sourceBaseUrl?: string;
  languages: LanguageOption[];
  models: ModelOption[];
}

export async function loadModelCatalog(url: string): Promise<ModelCatalog> {
  const response = await fetch(url, { cache: 'no-cache' });
  if (!response.ok) {
    throw new Error(`Не вдалося завантажити каталог моделей (${response.status}).`);
  }

  const catalog = (await response.json()) as ModelCatalog;
  if (
    !catalog.defaultModelId ||
    !Array.isArray(catalog.models) ||
    catalog.models.length === 0 ||
    catalog.models.some((model) =>
      !model.id ||
      !model.repository ||
      !model.wasmDtype ||
      !model.webgpuDtype ||
      !['mobile', 'desktop'].includes(model.recommendedDevice)
    ) ||
    !Array.isArray(catalog.languages) ||
    !catalog.languages.some((language) => language.id === 'auto')
  ) {
    throw new Error('Каталог моделей порожній або має неправильний формат.');
  }

  return catalog;
}
