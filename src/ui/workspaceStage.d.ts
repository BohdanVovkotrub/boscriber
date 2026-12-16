export type WorkspaceStage =
  | 'ready'
  | 'preparing'
  | 'recording'
  | 'live'
  | 'transcribing'
  | 'result';

export type ProgressSource = 'model-download' | 'transcription' | null;

export interface ProgressDisplay {
  phase: 'idle' | 'preparing' | 'processing' | 'transcribing' | 'clearing';
  label: string;
  stepDetail: string;
  percent: number | null;
}

export function humanizeWorkerStep(rawStatus?: string, options?: { windowed?: boolean }): string;

export function formatMediaDuration(durationSeconds?: number | null): string;

export function formatRemainingMinutesHint(remainingSeconds?: number | null): string;

export function estimateWaitHint(options?: {
  durationSeconds?: number | null;
  platform?: string;
  devicePreference?: string;
  webgpuAvailable?: boolean;
  modelId?: string;
}): string;

export type ResultOrigin = 'file' | 'live' | 'history';
export type ResultExitMode = 'pop-to-home' | 'pop-to-history' | 'reverse-live';

export function resolveResultNavigation(origin?: ResultOrigin): {
  backLabel: string;
  exitMode: ResultExitMode;
};

export function resolveWorkspaceStage(options?: {
  activity?: string;
  hasTranscript?: boolean;
  viewingResult?: boolean;
}): WorkspaceStage;

export interface ConfigStatusParts {
  modelEngine: string;
  languageLine: string;
}

export function formatModelOptionLabel(options?: {
  label?: string;
  cached?: boolean;
  risky?: boolean;
}): string;

export function formatConfigStatusParts(options?: {
  modelLabel?: string;
  languageLabel?: string;
  devicePreference?: string;
  inferenceDevice?: 'webgpu' | 'wasm' | null;
  platform?: string;
  webgpuAvailable?: boolean;
  hybridGpuSplitActive?: boolean;
  liveEngine?: 'whisper' | 'system';
  systemSpeechAvailable?: boolean;
}): ConfigStatusParts;

export function formatCompactConfigSummary(options?: {
  modelLabel?: string;
  languageLabel?: string;
  devicePreference?: string;
  inferenceDevice?: 'webgpu' | 'wasm' | null;
  platform?: string;
  webgpuAvailable?: boolean;
  hybridGpuSplitActive?: boolean;
  liveEngine?: 'whisper' | 'system';
  systemSpeechAvailable?: boolean;
}): string;

export function computeOfflineReadiness(options?: {
  swStatus?: string;
  shellAssetsReady?: boolean;
  selectedModelOfflineReady?: boolean;
}): boolean;

export function formatProgressDisplay(options?: {
  activity?: string;
  progress?: number | null;
  progressSource?: ProgressSource;
  modelName?: string;
  workerStatus?: string;
  windowed?: boolean;
}): ProgressDisplay;

export function shouldHighlightSettings(options?: {
  cacheAccessible?: boolean;
  showCertGuide?: boolean;
}): boolean;

export function extractPartialPreviewSnippet(text?: string, maxChars?: number): string;

export function resolveStopTranscriptionOutcome<T extends { text: string }>(options?: {
  partialText?: string;
  partialSegments?: T[];
}): {
  hasPartial: boolean;
  text: string;
  segments: T[];
  notice: string;
};
