import { useEffect, useRef, useState } from 'react';
import {
  detectDeviceProfile,
  isModelRiskyForProfile,
  type DeviceProfile,
  type LiveVadEngine,
  type LiveVadPreference,
} from '../features/device/deviceProfile.js';
import { createScreenWakeLockController } from '../features/device/screenWakeLock.js';
import {
  clearFlightRecorder,
  formatFlightLogText,
  initFlightRecorderSession,
  markFlightOperationEnd,
  markFlightOperationStart,
  readFlightRecorderSnapshot,
  recordFlightEvent,
} from '../features/diagnostics/crashFlightRecorder.js';
import {
  cleanupIncompleteCachedModels,
  purgeModelRepositoryFromCache,
} from '../features/models/modelCache.js';
import { loadModelCatalog, type LanguageOption, type ModelCatalog } from '../features/models/modelCatalog';
import {
  APPLE_SYSTEM_MODEL_ID,
  APPLE_SYSTEM_MODEL_LABEL,
  filterLanguagesForModel,
  isAppleSystemModelId,
  MWEX_ENGINE_NAME,
  resolveModelCapabilities,
  type ModelCapabilities,
} from '../features/models/modelCapabilities.js';
import {
  isLowAccuracyModel,
  loadUserPreferences,
  resolveInitialModelId,
  resolveNumBeams,
  saveUserPreferences,
  type DecodingQuality,
  type LiveEnginePreference,
} from '../features/models/userPreferences.js';
import {
  clearPendingModelDownload,
  consumePendingModelDownload,
  getModelAvailabilityState,
  getStorageSummary,
  inspectModelCache,
  markModelDownloadPending,
  registerOfflineServiceWorker,
  requestPersistentStorage,
  resetAllOfflineStorage,
  type ModelAvailabilityState,
  type ModelCacheInspection,
  type OfflineServiceWorkerStatus,
  type StorageSummary,
} from '../features/offline/offlineStorage.js';
import { resolveAppPath } from '../features/offline/appPaths.js';
import { decodeAndResampleAudio, readAudioDuration } from '../features/transcription/audio';
import {
  isSupportedMediaFile,
  isVideoFile,
  MEDIA_FILE_ACCEPT,
} from '../features/transcription/audioFile.js';
import {
  computeWindowedGlobalProgress,
  estimateActiveWindowRemainingSeconds,
  humanizeProcessingError,
  isFatalWasmMemoryError,
  planNextWindowRange,
  resolveStreamingWindowSeconds,
  shouldRecycleAsrWorker,
  shouldUseWindowedAudioDecoding,
  splitTrailingBoundarySegments,
  type ActiveWindowTimingSample,
} from '../features/transcription/windowedAudio.js';
import { splitLongSpeechRegions } from '../features/transcription/speechSegments.js';
import { shouldUseWgpuWhisperRunner } from '../features/transcription/wgpu/wgpuWhisperPlan.js';
import { disposeSharedWgpuWorker, runWgpuWhisperSegments } from '../features/transcription/wgpu/runWgpuWhisper';
import { segmentSpeechZeroWasm } from '../features/transcription/wgpu/zeroWasmVad.js';
import {
  appendCpuFallbackRecommendation,
  classifySplitError,
  isHybridGpuSplitProfile,
  resolveSplitModelProfile,
  resolveSplitStreamingWindowSeconds,
  shouldUseSplitWhisperRunner,
} from '../features/transcription/splitWhisperPlan.js';
import { preloadSplitModelArtifacts } from '../features/transcription/splitOnnxCache';
import { runSplitWhisperSegments } from '../features/transcription/runSplitWhisper';
import type { SplitInputSegment } from '../features/transcription/splitWhisperOrchestrator.js';
import { runSileroVadInDisposableWorker } from '../features/transcription/runSileroVadWorker';
import type { AudioSegmentDiagnostic } from '../features/transcription/audioDiagnostics';
import type { DevicePreference } from '../features/transcription/inferenceDevice';
import {
  DEFAULT_MICROPHONE_CONFIG,
  startLiveCapture,
  startRecCapture,
  type MicrophoneConfig,
  type RecCaptureHandle,
} from '../features/transcription/microphoneCapture';
import {
  detectSystemSpeechSupport,
  resolveSpeechRecognitionLang,
  startSystemSpeechSession,
  SYSTEM_SPEECH_PRIVACY_NOTICE,
  type SystemSpeechSessionState,
  type SystemSpeechSupport,
} from '../features/transcription/systemSpeechRecognition.js';
import {
  buildExportFileMeta,
  buildTranscriptExport,
  triggerTextDownload,
  type TranscriptExportFormat,
} from '../features/transcription/transcriptExport.js';
import {
  addTranscriptHistoryItem,
  clearTranscriptHistory,
  deleteTranscriptHistoryItem,
  loadTranscriptHistory,
  updateTranscriptHistoryItem,
  upsertTranscriptHistoryItem,
  type TranscriptHistoryItem,
} from '../features/transcription/transcriptHistory.js';
import type { WorkerRequest, WorkerResponse } from '../features/transcription/transcriptionTypes';
import {
  startOrchestratedLiveSession,
  type LiveSegmentOutput,
  type OrchestratedLiveSession,
} from './liveSessionOrchestrator.js';
import { copyTextWithFallback } from '../ui/clipboard.js';
import { computePartialReliefSeconds, resolveCatScene, type CatScene } from '../ui/catMood.js';
import {
  computeOfflineReadiness,
  estimateWaitHint,
  extractPartialPreviewSnippet,
  formatConfigStatusParts,
  formatProgressDisplay,
  formatRemainingMinutesHint,
  resolveStopTranscriptionOutcome,
  resolveWorkspaceStage,
  shouldHighlightSettings,
  type ConfigStatusParts,
  type ProgressDisplay,
  type ProgressSource,
  type WorkspaceStage,
} from '../ui/workspaceStage.js';

export interface AppConfig {
  appName: string;
  defaultLanguage: string;
  defaultDevicePreference?: DevicePreference;
  defaultLiveVadPreference?: LiveVadPreference;
  chunkDurationSeconds: number;
  chunkStrideSeconds: number;
  minSpeechChunkSeconds: number;
  audioSampleRate: number;
  debugLogging: boolean;
  microphone?: Partial<MicrophoneConfig>;
  modelCatalogUrl: string;
}

export type Activity =
  | 'idle'
  | 'loading-model'
  | 'clearing-cache'
  | 'preparing-audio'
  | 'transcribing'
  | 'recording'
  | 'live'
  | 'error';

export type RetryableAction = 'rec' | 'live' | 'file' | null;
export type ErrorRecoveryAction = 'switch-to-whisper' | 'pick-language' | 'open-partial' | 'switch-to-cpu' | null;
export type LiveConnectionState = 'idle' | SystemSpeechSessionState;

type ActiveLiveSession = Pick<OrchestratedLiveSession, 'stop' | 'abort'> & {
  activeVadEngine?: LiveVadEngine;
};

export type TranscriptSegment = {
  start: number;
  end: number;
  text: string;
  language?: string;
};

export type SegmentDiagnostics = {
  vadSegments: AudioSegmentDiagnostic[];
  inferenceSegments: AudioSegmentDiagnostic[];
};

export interface WhisperViewModel {
  state: {
    appName: string;
    appReady: boolean;
    stage: WorkspaceStage;
    activity: Activity;
    isOnline: boolean;
    isOfflineReady: boolean;
    isRecording: boolean;
    isLive: boolean;
    isProcessing: boolean;
    isBusy: boolean;
    catalog: ModelCatalog | null;
    deviceProfile: DeviceProfile | null;
    selectedModelId: string;
    selectedModel: ModelCatalog['models'][number] | undefined;
    selectedModelRisky: boolean;
    selectedModelCached: boolean;
    modelReady: boolean;
    modelAvailability: ModelAvailabilityState;
    inferenceDevice: 'webgpu' | 'wasm' | null;
    devicePreference: DevicePreference;
    webgpuOptionAvailable: boolean;
    autoDeviceLabel: string;
    liveVadPreference: LiveVadPreference;
    autoLiveVadLabel: string;
    activeLiveVadEngine: LiveVadEngine;
    liveEngine: LiveEnginePreference;
    activeLiveEngine: LiveEnginePreference;
    liveConnectionState: LiveConnectionState;
    showSystemLiveOption: boolean;
    systemSpeechSupport: SystemSpeechSupport;
    systemSpeechPrivacyPromptOpen: boolean;
    systemSpeechPrivacyNotice: string;
    selectedLanguage: string;
    selectedLanguageLabel: string;
    decodingQuality: DecodingQuality;
    configStatusParts: ConfigStatusParts;
    compactConfigSummary: string;
    selectedFile: File | null;
    selectedFileKind: 'audio' | 'video' | null;
    selectedFileName: string;
    isExtractingVideoAudio: boolean;
    videoExtractProgress: number | null;
    canStartSelectedFile: boolean;
    resultSourceName: string;
    fileDuration: number | null;
    filePreviewUrl: string | null;
    hasSavedResult: boolean;
    audioFileAccept: string;
    progressDisplay: ProgressDisplay;
    waitHint: string;
    catScene: CatScene;
    liveModelPreparing: boolean;
    liveModelProgress: number | null;
    micSeconds: number;
    micLevel: number;
    micNotice: string;
    liveSpeaking: boolean;
    liveQueueCount: number;
    liveStopping: boolean;
    liveInterimText: string;
    partialPreviewText: string;
    transcript: string;
    transcriptSegments: TranscriptSegment[];
    history: TranscriptHistoryItem[];
    showQualityUpgradeHint: boolean;
    segmentDiagnostics: SegmentDiagnostics | null;
    errorMessage: string;
    errorAction: ErrorRecoveryAction;
    canRetry: boolean;
    swStatus: OfflineServiceWorkerStatus;
    swMessage: string;
    storageSummary: StorageSummary | null;
    modelCacheStatus: ModelCacheInspection | null;
    cachedModelLabels: string[];
    showCertGuide: boolean;
    settingsNeedsAttention: boolean;
    confirmFullReset: boolean;
    flightLogText: string;
    flightLogCrashDetected: boolean;
    flightLogSending: boolean;
    flightLogNotice: string;
    activeModelId: string;
    modelCapabilities: ModelCapabilities;
    availableLanguages: LanguageOption[];
  };
  actions: {
    selectModel: (modelId: string) => void;
    selectDevicePreference: (preference: DevicePreference) => void;
    selectLiveVadPreference: (preference: LiveVadPreference) => void;
    selectLiveEngine: (engine: LiveEnginePreference) => void;
    acceptSystemSpeechNoticeAndStart: () => Promise<void>;
    dismissSystemSpeechPrivacyPrompt: (switchToWhisper?: boolean) => void;
    selectLanguage: (languageId: string) => void;
    selectDecodingQuality: (quality: DecodingQuality) => void;
    handleLoadModel: () => void;
    handleFileChange: (file: File | undefined) => Promise<void>;
    handleStartFileTranscription: () => Promise<void>;
    stopFileTranscription: () => void;
    clearSelectedFile: () => void;
    startNewSession: () => void;
    returnToResult: () => void;
    handleRecToggle: () => Promise<void>;
    handleLiveToggle: () => Promise<void>;
    retryLastAction: () => Promise<void>;
    handleCopyTranscript: (format?: TranscriptExportFormat) => Promise<void>;
    handleDownloadTranscript: (format: TranscriptExportFormat) => void;
    saveEditedTranscript: (updates: { text: string; segments?: TranscriptSegment[] }) => void;
    renameResultSource: (nextName: string) => void;
    openHistoryItem: (id: string) => void;
    deleteHistoryItem: (id: string) => void;
    clearHistory: () => void;
    refreshStorageSummary: () => Promise<void>;
    handleFullReset: () => Promise<void>;
    cancelFullReset: () => void;
    dismissNotice: () => void;
    refreshFlightLog: () => void;
    copyFlightLog: () => Promise<void>;
    sendFlightLogToServer: () => Promise<void>;
    clearFlightLog: () => void;
  };
}

const OFFLINE_NEEDS_NETWORK_MESSAGE =
  'Немає підключення до мережі. Для першого запуску потрібен інтернет, після чого розпізнавання працюватиме офлайн.';

export function formatClock(totalSeconds: number) {
  const safeSeconds = Math.max(0, Math.floor(totalSeconds));
  const minutes = Math.floor(safeSeconds / 60);
  const seconds = safeSeconds % 60;
  return `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`;
}

export function useWhisperController(): WhisperViewModel {
  const workerRef = useRef<Worker | null>(null);
  const workerHasLoadedModelRef = useRef(false);
  const pendingModelLoadRef = useRef<{
    resolve: (device: 'webgpu' | 'wasm') => void;
    reject: (error: Error) => void;
  } | null>(null);
  const recCaptureRef = useRef<RecCaptureHandle | null>(null);
  const liveSessionRef = useRef<ActiveLiveSession | null>(null);
  const liveSessionIdRef = useRef(0);
  const liveSegmentSequenceRef = useRef(0);
  const pendingLiveRequestsRef = useRef<
    Map<number, { resolve: (result: LiveSegmentOutput) => void; reject: (error: Error) => void }>
  >(new Map());
  const lastFileRef = useRef<File | null>(null);
  const lastRecordedSamplesRef = useRef<Float32Array | null>(null);
  const lastRecordedDurationRef = useRef<number | null>(null);
  const lastActionRef = useRef<RetryableAction>(null);
  const liveTranscriptAccumRef = useRef('');
  const liveSegmentsAccumRef = useRef<TranscriptSegment[]>([]);
  const filePartialTranscriptRef = useRef('');
  const filePartialSegmentsRef = useRef<TranscriptSegment[]>([]);
  const fileSessionIdRef = useRef(0);
  const filePrepIdRef = useRef(0);
  const videoProbeRef = useRef<{
    durationSeconds: number;
    canStreamDecode: boolean;
    canSlicePackets?: boolean;
    audioCodec?: string | null;
  } | null>(null);
  const videoExtractAbortRef = useRef<AbortController | null>(null);
  const vadAbortRef = useRef<AbortController | null>(null);
  const splitAbortRef = useRef<AbortController | null>(null);
  const isWindowedVideoRunRef = useRef(false);
  const windowProgressRangeRef = useRef<{ start: number; end: number; total: number } | null>(null);
  const windowedProgressRef = useRef<number | null>(null);
  const windowedSawModelDownloadRef = useRef(false);
  const wakeLockRef = useRef<ReturnType<typeof createScreenWakeLockController> | null>(null);
  const pendingWindowTranscribeRef = useRef<{
    resolve: (result: { nextWindowStartSeconds: number | null; device: 'webgpu' | 'wasm' }) => void;
    reject: (error: Error) => void;
  } | null>(null);
  const activeHistoryIdRef = useRef<string | null>(null);
  const resultSourceNameRef = useRef('');

  const [appConfig, setAppConfig] = useState<AppConfig | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [deviceProfile, setDeviceProfile] = useState<DeviceProfile | null>(null);
  const [isOnline, setIsOnline] = useState(() => (typeof navigator !== 'undefined' ? navigator.onLine : true));
  const [swStatus, setSwStatus] = useState<OfflineServiceWorkerStatus>('installing');
  const [swMessage, setSwMessage] = useState('Перевірка офлайн-оболонки…');
  const [caCertAvailable, setCaCertAvailable] = useState(false);
  const [storageSummary, setStorageSummary] = useState<StorageSummary | null>(null);
  const [modelCacheStatus, setModelCacheStatus] = useState<ModelCacheInspection | null>(null);
  const [confirmFullReset, setConfirmFullReset] = useState(false);
  const [flightLogText, setFlightLogText] = useState(() => formatFlightLogText(readFlightRecorderSnapshot()));
  const [flightLogCrashDetected, setFlightLogCrashDetected] = useState(() => readFlightRecorderSnapshot().hasCrash);
  const [flightLogSending, setFlightLogSending] = useState(false);
  const [flightLogNotice, setFlightLogNotice] = useState('');
  const [activity, setActivity] = useState<Activity>('idle');
  const [modelReady, setModelReady] = useState(false);
  const [inferenceDevice, setInferenceDevice] = useState<'webgpu' | 'wasm' | null>(null);
  const [selectedModelId, setSelectedModelId] = useState('');
  const [devicePreference, setDevicePreference] = useState<DevicePreference>('auto');
  const [liveVadPreference, setLiveVadPreference] = useState<LiveVadPreference>('auto');
  const [activeLiveVadEngine, setActiveLiveVadEngine] = useState<LiveVadEngine>('silero');
  const [systemSpeechSupport] = useState<SystemSpeechSupport>(() =>
    detectSystemSpeechSupport(typeof window !== 'undefined' ? window : globalThis, { appleOnly: true }),
  );
  const [liveEngine, setLiveEngine] = useState<LiveEnginePreference>('whisper');
  const [activeLiveEngine, setActiveLiveEngine] = useState<LiveEnginePreference>('whisper');
  const [liveConnectionState, setLiveConnectionState] = useState<LiveConnectionState>('idle');
  const [systemSpeechNoticeAccepted, setSystemSpeechNoticeAccepted] = useState(false);
  const [systemSpeechPrivacyPromptOpen, setSystemSpeechPrivacyPromptOpen] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [progressSource, setProgressSource] = useState<ProgressSource>(null);
  const [workerStatus, setWorkerStatus] = useState('');
  const [isWindowedRun, setIsWindowedRun] = useState(false);
  const [windowedCompletedAudioSeconds, setWindowedCompletedAudioSeconds] = useState(0);
  const [windowedTotalAudioSeconds, setWindowedTotalAudioSeconds] = useState(0);
  const [windowedTimingSamples, setWindowedTimingSamples] = useState<ActiveWindowTimingSample[]>([]);
  const [processingElapsedSeconds, setProcessingElapsedSeconds] = useState(0);
  const [catBoredomSeconds, setCatBoredomSeconds] = useState(0);
  const [catSessionSeed, setCatSessionSeed] = useState(0);
  const [errorVariant, setErrorVariant] = useState(0);
  const [liveModelPreparing, setLiveModelPreparing] = useState(false);
  const [liveModelProgress, setLiveModelProgress] = useState<number | null>(null);
  const [selectedLanguage, setSelectedLanguage] = useState('auto');
  const [decodingQuality, setDecodingQuality] = useState<DecodingQuality>('standard');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedFileKind, setSelectedFileKind] = useState<'audio' | 'video' | null>(null);
  const [selectedFileName, setSelectedFileName] = useState('');
  const [isExtractingVideoAudio, setIsExtractingVideoAudio] = useState(false);
  const [videoExtractProgress, setVideoExtractProgress] = useState<number | null>(null);
  const [videoReadyToStart, setVideoReadyToStart] = useState(false);
  const [resultSourceName, setResultSourceName] = useState('');
  const [fileDuration, setFileDuration] = useState<number | null>(null);
  const [filePreviewUrl, setFilePreviewUrl] = useState<string | null>(null);
  const [viewingResult, setViewingResult] = useState(false);
  const [micSeconds, setMicSeconds] = useState(0);
  const [micLevel, setMicLevel] = useState(0);
  const [micNotice, setMicNotice] = useState('');
  const [liveSpeaking, setLiveSpeaking] = useState(false);
  const [liveQueueCount, setLiveQueueCount] = useState(0);
  const [liveStopping, setLiveStopping] = useState(false);
  const [liveInterimText, setLiveInterimText] = useState('');
  const [transcript, setTranscript] = useState('');
  const [transcriptSegments, setTranscriptSegments] = useState<TranscriptSegment[]>([]);
  const [history, setHistory] = useState<TranscriptHistoryItem[]>(() => loadTranscriptHistory());
  const [resultModelId, setResultModelId] = useState('');
  const [segmentDiagnostics, setSegmentDiagnostics] = useState<SegmentDiagnostics | null>(null);
  const [errorMessage, setErrorMessage] = useState('');
  const [errorAction, setErrorAction] = useState<ErrorRecoveryAction>(null);
  const [canRetry, setCanRetry] = useState(false);

  const modelReadyRef = useRef(modelReady);
  modelReadyRef.current = modelReady;
  const selectedModelCachedRef = useRef(false);
  const isOfflineReadyRef = useRef(false);
  const isOnlineRef = useRef(isOnline);
  isOnlineRef.current = isOnline;
  const activityRef = useRef(activity);
  activityRef.current = activity;
  const inferenceDeviceRef = useRef(inferenceDevice);
  inferenceDeviceRef.current = inferenceDevice;
  const appConfigRef = useRef(appConfig);
  appConfigRef.current = appConfig;
  const catalogRef = useRef(catalog);
  catalogRef.current = catalog;
  const deviceProfileRef = useRef(deviceProfile);
  deviceProfileRef.current = deviceProfile;
  const selectedModelIdRef = useRef(selectedModelId);
  selectedModelIdRef.current = selectedModelId;
  const devicePreferenceRef = useRef(devicePreference);
  devicePreferenceRef.current = devicePreference;
  const selectedLanguageRef = useRef(selectedLanguage);
  selectedLanguageRef.current = selectedLanguage;
  const decodingQualityRef = useRef(decodingQuality);
  decodingQualityRef.current = decodingQuality;
  const liveEngineRef = useRef(liveEngine);
  liveEngineRef.current = liveEngine;
  const activeLiveEngineRef = useRef(activeLiveEngine);
  activeLiveEngineRef.current = activeLiveEngine;
  const systemSpeechNoticeAcceptedRef = useRef(systemSpeechNoticeAccepted);
  systemSpeechNoticeAcceptedRef.current = systemSpeechNoticeAccepted;

  // Preview URL is created ONLY while on the ready confirmation screen (never during transcription),
  // so iOS Safari immediately destroys <video> HEVC frame buffers before Whisper loads.
  useEffect(() => {
    const busy =
      activity === 'loading-model' ||
      activity === 'clearing-cache' ||
      activity === 'preparing-audio' ||
      activity === 'transcribing' ||
      activity === 'recording' ||
      activity === 'live';
    if (!selectedFile || busy || viewingResult) {
      setFilePreviewUrl(null);
      return;
    }
    const objectUrl = URL.createObjectURL(selectedFile);
    setFilePreviewUrl(objectUrl);
    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [selectedFile, activity, viewingResult]);

  useEffect(() => {
    let isMounted = true;

    async function loadConfiguration() {
      try {
        const configResponse = await fetch(
          resolveAppPath('/config/app.config.json', import.meta.env.BASE_URL),
          { cache: 'no-cache' },
        );
        if (!configResponse.ok) {
          throw new Error(`Не вдалося завантажити налаштування застосунку (${configResponse.status}).`);
        }

        const [config, detectedProfile] = await Promise.all([
          configResponse.json() as Promise<AppConfig>,
          detectDeviceProfile(),
        ]);
        const modelCatalog = await loadModelCatalog(
          resolveAppPath(config.modelCatalogUrl, import.meta.env.BASE_URL),
        );
        const pendingDownload = consumePendingModelDownload();
        let recoveredDeletedEntries = 0;
        const recoveredLabels: string[] = [];

        if (pendingDownload?.repository) {
          const purgeResult = await purgeModelRepositoryFromCache(pendingDownload.repository);
          recoveredDeletedEntries += purgeResult.deletedEntries;
          if (purgeResult.deletedEntries > 0) {
            recoveredLabels.push(pendingDownload.label.split(' · ')[0]);
          }
        }

        const orphanCleanup = await cleanupIncompleteCachedModels(modelCatalog.models);
        recoveredDeletedEntries += orphanCleanup.deletedEntries;
        for (const cleanedId of orphanCleanup.cleanedModelIds) {
          const modelLabel = modelCatalog.models.find((m) => m.id === cleanedId)?.label.split(' · ')[0] ?? cleanedId;
          if (!recoveredLabels.includes(modelLabel)) {
            recoveredLabels.push(modelLabel);
          }
        }

        const savedPrefs = loadUserPreferences();
        const initialWebGpuAvailable = detectedProfile.availableDevicePreferences.includes('webgpu');
        const candidateDevicePref = (savedPrefs.devicePreference ?? config.defaultDevicePreference ?? 'auto') as DevicePreference;
        const initialDevicePref: DevicePreference =
          candidateDevicePref === 'mwex-gpu'
            ? initialWebGpuAvailable
              ? 'mwex-gpu'
              : 'auto'
            : detectedProfile.availableDevicePreferences.includes(candidateDevicePref)
              ? candidateDevicePref
              : 'auto';

        const [cacheStatus, freshSummary] = await Promise.all([
          inspectModelCache(modelCatalog.models, undefined, {
            platform: detectedProfile.platform,
            devicePreference: initialDevicePref,
            webgpuAvailable: initialWebGpuAvailable,
          }),
          getStorageSummary(),
        ]);
        const bootFlight = initFlightRecorderSession({
          platform: detectedProfile.platform,
          device: detectedProfile.summaryLabel,
          standalone: freshSummary.isStandalone,
          cachedModels: cacheStatus.cachedModelIds.join(',') || 'none',
          recoveredEntries: recoveredDeletedEntries,
        });
        if (isMounted) {
          setFlightLogText(formatFlightLogText(readFlightRecorderSnapshot()));
          setFlightLogCrashDetected(bootFlight.crashDetected || readFlightRecorderSnapshot().hasCrash);
          const initialModelId = resolveInitialModelId({
            savedModelId: savedPrefs.modelId,
            catalogModels: modelCatalog.models,
            defaultModelId: modelCatalog.defaultModelId,
            deviceProfile: detectedProfile,
          });
          const validLanguageIds = new Set(modelCatalog.languages.map((lang) => lang.id));
          const initialLanguage =
            savedPrefs.languageId && validLanguageIds.has(savedPrefs.languageId)
              ? savedPrefs.languageId
              : config.defaultLanguage;
          const candidateVad = savedPrefs.liveVadPreference;
          const initialLiveVad: LiveVadPreference =
            candidateVad === 'auto' || candidateVad === 'silero' || candidateVad === 'energy'
              ? candidateVad
              : (config.defaultLiveVadPreference ?? 'auto');
          const initialLiveEngine: LiveEnginePreference =
            systemSpeechSupport.appleDevice && savedPrefs.liveEngine === 'system'
              ? 'system'
              : 'whisper';

          setAppConfig(config);
          setCatalog(modelCatalog);
          setDeviceProfile(detectedProfile);
          setModelCacheStatus(cacheStatus);
          setStorageSummary(freshSummary);
          setSelectedModelId(initialModelId);
          setSelectedLanguage(initialLanguage);
          setDecodingQuality(savedPrefs.decodingQuality === 'accurate' ? 'accurate' : 'standard');
          setDevicePreference(initialDevicePref);
          setLiveVadPreference(initialLiveVad);
          setLiveEngine(initialLiveEngine);
          setActiveLiveEngine(initialLiveEngine);
          setSystemSpeechNoticeAccepted(Boolean(savedPrefs.systemSpeechNoticeAccepted));
          if (recoveredDeletedEntries > 0) {
            const labelPart = recoveredLabels.length > 0 ? ` (${recoveredLabels.join(', ')})` : '';
            setMicNotice(
              `Виявлено перерване завантаження${labelPart} — незавершені файли (${recoveredDeletedEntries}) автоматично очищено.`,
            );
          } else if (
            bootFlight.crashDetected &&
            bootFlight.interruptedPrevious?.operation === 'file' &&
            initialDevicePref !== 'wasm'
          ) {
            const crashedModel = modelCatalog.models.find(
              (m) => m.id === bootFlight.interruptedPrevious?.modelId,
            );
            const crashedSplitProfile = resolveSplitModelProfile(crashedModel, {
              platform: detectedProfile.platform,
              devicePreference: initialDevicePref,
              webgpuAvailable: initialWebGpuAvailable,
            });
            if (isHybridGpuSplitProfile(crashedSplitProfile)) {
              setErrorMessage(
                appendCpuFallbackRecommendation(
                  'Попереднє розпізнавання у швидкому GPU-режимі було перервано браузером.',
                ),
              );
              setErrorAction('switch-to-cpu');
            }
          }
        }
      } catch (error) {
        if (isMounted) {
          setErrorMessage(error instanceof Error ? error.message : 'Не вдалося завантажити налаштування.');
          setActivity('error');
        }
      }
    }

    void loadConfiguration();
    return () => {
      isMounted = false;
    };
  }, []);

  function syncFlightLogView() {
    const snap = readFlightRecorderSnapshot();
    setFlightLogText(formatFlightLogText(snap));
    setFlightLogCrashDetected(snap.hasCrash);
  }

  async function refreshStorageSummary(overrideDevicePref?: DevicePreference) {
    const hasWebGpu = deviceProfileRef.current?.availableDevicePreferences.includes('webgpu') ?? true;
    const [summary, cacheStatus] = await Promise.all([
      getStorageSummary(),
      inspectModelCache(catalogRef.current?.models ?? [], undefined, {
        platform: deviceProfileRef.current?.platform,
        devicePreference: overrideDevicePref ?? devicePreferenceRef.current,
        webgpuAvailable: hasWebGpu,
      }),
    ]);
    setStorageSummary(summary);
    setModelCacheStatus(cacheStatus);
  }

  useEffect(() => {
    let isMounted = true;
    const handleOnline = () => setIsOnline(true);
    const handleOffline = () => setIsOnline(false);
    window.addEventListener('online', handleOnline);
    window.addEventListener('offline', handleOffline);

    async function initOfflineSupport() {
      const [swResult, summary] = await Promise.all([
        registerOfflineServiceWorker({
          scriptUrl: resolveAppPath('/sw.js', import.meta.env.BASE_URL),
        }),
        getStorageSummary(),
      ]);
      if (!isMounted) return;
      setSwStatus(swResult.status);
      setSwMessage(swResult.message);
      setStorageSummary(summary);

      if (swResult.status !== 'ready') {
        try {
          const certCheck = await fetch(
            resolveAppPath('/certs/rootCA.crt', import.meta.env.BASE_URL),
            { method: 'HEAD', cache: 'no-store' },
          );
          if (isMounted) setCaCertAvailable(certCheck.ok);
        } catch {
          if (isMounted) setCaCertAvailable(false);
        }
      } else {
        setCaCertAvailable(false);
      }

      const installingWorker = swResult.registration?.installing ?? swResult.registration?.waiting;
      if (installingWorker) {
        installingWorker.addEventListener('statechange', () => {
          if (!isMounted) return;
          if (installingWorker.state === 'activated') {
            setSwStatus('ready');
            setSwMessage('Офлайн-оболонка активна: застосунок зможе відкриватися без мережі.');
            void refreshStorageSummary();
          }
        });
      }
    }

    void initOfflineSupport();
    return () => {
      isMounted = false;
      window.removeEventListener('online', handleOnline);
      window.removeEventListener('offline', handleOffline);
    };
  }, []);

  function rejectPendingLiveRequests(reason: string) {
    const error = new Error(reason);
    for (const pending of pendingLiveRequestsRef.current.values()) {
      pending.reject(error);
    }
    pendingLiveRequestsRef.current.clear();
    if (pendingModelLoadRef.current) {
      pendingModelLoadRef.current.reject(error);
      pendingModelLoadRef.current = null;
    }
    if (pendingWindowTranscribeRef.current) {
      pendingWindowTranscribeRef.current.reject(error);
      pendingWindowTranscribeRef.current = null;
    }
  }

  function checkpointFileHistory(text: string, segments: TranscriptSegment[], fallbackSource = 'Аудіофайл') {
    const cleanText = text.trim();
    if (!cleanText) return false;
    const sourceLabel =
      resultSourceNameRef.current ||
      (lastActionRef.current === 'rec' ? 'Запис із мікрофона' : fallbackSource);
    const saved = upsertTranscriptHistoryItem({
      id: activeHistoryIdRef.current,
      sourceName: sourceLabel,
      modelId: selectedModelIdRef.current,
      text: cleanText,
      segments,
    });
    activeHistoryIdRef.current = saved.id;
    setHistory(saved.items);
    return true;
  }

  function createAsrWorker() {
    const worker = new Worker(
      new URL('../features/transcription/asr.worker.ts', import.meta.url),
      { type: 'module' },
    );
    workerHasLoadedModelRef.current = false;

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      if (workerRef.current !== worker) return;
      const message = event.data;
      if (message.type === 'debug-log') {
        console.info('[Whisper Web ASR]', message.record);
      } else if (message.type === 'progress') {
        const isModelDownload = /завантаження файлів моделі/i.test(message.status);
        const numericProgress =
          typeof message.progress === 'number' && Number.isFinite(message.progress)
            ? message.progress
            : null;

        if (activityRef.current === 'live') {
          if (isModelDownload && numericProgress !== null) {
            setLiveModelProgress(Math.round(numericProgress));
          }
        } else if (isModelDownload) {
          if (isWindowedVideoRunRef.current) {
            windowedSawModelDownloadRef.current = true;
          }
          setProgress(numericProgress);
          setProgressSource('model-download');
          setWorkerStatus(message.status);
          setActivity((current) =>
            current === 'transcribing' || current === 'live' || current === 'recording' ? current : 'loading-model',
          );
        } else if (isWindowedVideoRunRef.current && windowProgressRangeRef.current) {
          const range = windowProgressRangeRef.current;
          const displayProgress = computeWindowedGlobalProgress({
            windowStart: range.start,
            windowEnd: range.end,
            totalDuration: range.total,
            localPercent: numericProgress,
            previousProgress: windowedProgressRef.current,
          });
          windowedProgressRef.current = displayProgress;
          setProgress(displayProgress);
          setProgressSource('transcription');
          setWorkerStatus(message.status);
          setActivity((current) =>
            current === 'transcribing' || current === 'live' || current === 'recording' ? current : 'loading-model',
          );
        } else {
          setProgress(numericProgress);
          setProgressSource('transcription');
          setWorkerStatus(message.status);
          setActivity((current) =>
            current === 'transcribing' || current === 'live' || current === 'recording' ? current : 'loading-model',
          );
        }
      } else if (message.type === 'segment-diagnostics') {
        setSegmentDiagnostics({
          vadSegments: message.vadSegments,
          inferenceSegments: message.inferenceSegments,
        });
      } else if (message.type === 'model-ready') {
        clearPendingModelDownload();
        workerHasLoadedModelRef.current = true;
        setModelReady(true);
        setInferenceDevice(message.device);
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setLiveModelProgress(null);
        setErrorMessage('');
        setCanRetry(false);
        setActivity((current) => (current === 'live' ? current : 'idle'));
        if (pendingModelLoadRef.current) {
          pendingModelLoadRef.current.resolve(message.device);
          pendingModelLoadRef.current = null;
        }
        void requestPersistentStorage().finally(() => {
          void refreshStorageSummary();
        });
      } else if (message.type === 'transcript-partial') {
        const piece = message.segment.text.trim();
        if (piece) {
          filePartialTranscriptRef.current = filePartialTranscriptRef.current
            ? `${filePartialTranscriptRef.current}\n${piece}`
            : piece;
          const nextSeg: TranscriptSegment = {
            start: message.segment.start,
            end: message.segment.end,
            text: piece,
            language: message.segment.language,
          };
          filePartialSegmentsRef.current = [...filePartialSegmentsRef.current, nextSeg];
          setTranscript(filePartialTranscriptRef.current);
          setTranscriptSegments(filePartialSegmentsRef.current);
          setResultModelId(selectedModelIdRef.current);
          setInferenceDevice(message.device);
          // Auto-checkpoint partial progress into History so iOS OOM / tab reloads never lose transcribed work.
          checkpointFileHistory(filePartialTranscriptRef.current, filePartialSegmentsRef.current);
          const relief = computePartialReliefSeconds(piece.length);
          if (relief > 0) {
            setCatBoredomSeconds((current) => Math.max(0, current - relief));
          }
        }
      } else if (message.type === 'transcript') {
        clearPendingModelDownload();
        workerHasLoadedModelRef.current = true;
        setModelReady(true);
        setInferenceDevice(message.device);
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.resolve({
            nextWindowStartSeconds: message.nextWindowStartSeconds ?? null,
            device: message.device,
          });
          return;
        }
        filePartialTranscriptRef.current = '';
        filePartialSegmentsRef.current = [];
        const cleanText = message.text.trim();
        const nextSegments = message.segments ?? [];
        setTranscript(cleanText);
        setTranscriptSegments(nextSegments);
        setResultModelId(selectedModelIdRef.current);
        setViewingResult(Boolean(cleanText));
        if (cleanText) {
          checkpointFileHistory(cleanText, nextSegments);
        }
        setSelectedFile(null);
        setSelectedFileKind(null);
        setFileDuration(null);
        videoProbeRef.current = null;
        setVideoReadyToStart(false);
        setIsExtractingVideoAudio(false);
        setVideoExtractProgress(null);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setCanRetry(false);
        if (!cleanText) {
          setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
        }
        markFlightOperationEnd('file', 'done', {
          modelId: selectedModelIdRef.current,
          device: message.device,
          segments: nextSegments.length,
          chars: cleanText.length,
        });
        syncFlightLogView();
        void refreshStorageSummary();
      } else if (message.type === 'live-transcript') {
        const pending = pendingLiveRequestsRef.current.get(message.segmentId);
        if (pending) {
          pendingLiveRequestsRef.current.delete(message.segmentId);
          pending.resolve({
            utteranceId: message.utteranceId,
            isInterim: message.isInterim,
            startSeconds: message.startSeconds,
            endSeconds: message.endSeconds,
            text: message.text,
            language: message.language,
            device: message.device,
          });
        }
      } else if (message.type === 'live-error') {
        const pending = pendingLiveRequestsRef.current.get(message.segmentId);
        if (pending) {
          pendingLiveRequestsRef.current.delete(message.segmentId);
          pending.reject(new Error(message.message));
        }
      } else if (message.type === 'cache-cleared') {
        clearPendingModelDownload();
        restartWorker();
        setModelReady(false);
        setInferenceDevice(null);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setErrorMessage('');
        setCanRetry(false);
        void refreshStorageSummary();
      } else if (message.type === 'error') {
        clearPendingModelDownload();
        const fatalWasm = isFatalWasmMemoryError(message.message);
        if (pendingModelLoadRef.current) {
          pendingModelLoadRef.current.reject(new Error(message.message));
          pendingModelLoadRef.current = null;
        }
        if (pendingWindowTranscribeRef.current) {
          pendingWindowTranscribeRef.current.reject(new Error(message.message));
          pendingWindowTranscribeRef.current = null;
        }
        if (fatalWasm) {
          restartWorker();
          setModelReady(false);
          setInferenceDevice(null);
        }
        if (activityRef.current !== 'live' && !isWindowedVideoRunRef.current) {
          const savedPartial = checkpointFileHistory(
            filePartialTranscriptRef.current,
            filePartialSegmentsRef.current,
          );
          if (savedPartial) {
            setTranscript(filePartialTranscriptRef.current.trim());
            setTranscriptSegments(filePartialSegmentsRef.current);
            setResultModelId(selectedModelIdRef.current);
          }
          setActivity('error');
          setProgress(null);
          setProgressSource(null);
          setWorkerStatus('');
          setErrorMessage(humanizeProcessingError(message.message, { hasPartial: savedPartial }));
          setErrorAction(savedPartial ? 'open-partial' : null);
          setErrorVariant((count) => count + 1);
          setCanRetry(lastActionRef.current !== null);
          markFlightOperationEnd('file', 'error', {
            modelId: selectedModelIdRef.current,
            savedPartial,
            message: message.message,
          });
          syncFlightLogView();
        }
        void refreshStorageSummary();
      }
    };

    worker.onerror = (event) => {
      if (workerRef.current !== worker) return;
      const workerError = new Error(event.message || 'Помилка у фоновому потоці розпізнавання.');
      rejectPendingLiveRequests(workerError.message);
      const savedPartial = checkpointFileHistory(
        filePartialTranscriptRef.current,
        filePartialSegmentsRef.current,
      );
      if (savedPartial) {
        setTranscript(filePartialTranscriptRef.current.trim());
        setTranscriptSegments(filePartialSegmentsRef.current);
        setResultModelId(selectedModelIdRef.current);
      }
      setActivity('error');
      setProgress(null);
      setProgressSource(null);
      setWorkerStatus('');
      setErrorMessage(humanizeProcessingError(workerError.message, { hasPartial: savedPartial }));
      setErrorAction(savedPartial ? 'open-partial' : null);
      setErrorVariant((count) => count + 1);
      setCanRetry(lastActionRef.current !== null);
    };

    workerRef.current = worker;
    return worker;
  }

  function restartWorker() {
    const previous = workerRef.current;
    workerRef.current = null;
    if (previous) {
      previous.terminate();
    }
    rejectPendingLiveRequests('Фоновий потік розпізнавання перезапущено.');
    return createAsrWorker();
  }

  useEffect(() => {
    createAsrWorker();

    return () => {
      videoExtractAbortRef.current?.abort();
      vadAbortRef.current?.abort();
      splitAbortRef.current?.abort();
      disposeSharedWgpuWorker();
      void recCaptureRef.current?.stop();
      void liveSessionRef.current?.abort();
      rejectPendingLiveRequests('Фоновий потік розпізнавання зупинено.');
      workerRef.current?.terminate();
      workerRef.current = null;
    };
  }, []);

  const selectedModel = catalog?.models.find((model) => model.id === selectedModelId);
  const micConfig: MicrophoneConfig = {
    ...DEFAULT_MICROPHONE_CONFIG,
    ...(appConfig?.microphone ?? {}),
  };
  const isRecording = activity === 'recording';
  const isLive = activity === 'live';
  const isProcessing =
    activity === 'loading-model' ||
    activity === 'clearing-cache' ||
    activity === 'preparing-audio' ||
    activity === 'transcribing';
  const isBusy = isProcessing || isRecording || isLive;

  // Keep the mobile screen awake during active transcription or microphone recording
  // so iOS Safari does not suspend Web Workers mid-job.
  useEffect(() => {
    if (!wakeLockRef.current) {
      wakeLockRef.current = createScreenWakeLockController();
    }
    const wakeLock = wakeLockRef.current;
    if (isBusy) {
      void wakeLock.acquire();
    } else {
      void wakeLock.release();
    }
    return () => {
      void wakeLock.release();
    };
  }, [isBusy]);

  useEffect(() => {
    if (!isProcessing) {
      setProcessingElapsedSeconds(0);
      setCatBoredomSeconds(0);
      return;
    }
    setCatSessionSeed((seed) => seed + 1);
    const startedAt = performance.now();
    setProcessingElapsedSeconds(0);
    setCatBoredomSeconds(0);
    const timer = window.setInterval(() => {
      setProcessingElapsedSeconds(Math.floor((performance.now() - startedAt) / 1000));
      setCatBoredomSeconds((current) => current + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isProcessing]);

  function resolvePipelineLanguage(languageId: string) {
    return catalogRef.current?.languages.find((language) => language.id === languageId)?.pipelineValue ?? null;
  }

  function ensureNetworkIfNeeded() {
    if (!isOnlineRef.current && !isOfflineReadyRef.current && !modelReadyRef.current) {
      setErrorMessage(OFFLINE_NEEDS_NETWORK_MESSAGE);
      setCanRetry(true);
      setActivity('error');
      return false;
    }
    return true;
  }

  function ensureModelLoadedInWorker(options: { keepActivity?: boolean } = {}): Promise<'webgpu' | 'wasm'> {
    if (modelReadyRef.current && inferenceDeviceRef.current) {
      return Promise.resolve(inferenceDeviceRef.current);
    }
    const model = catalogRef.current?.models.find((item) => item.id === selectedModelIdRef.current);
    if (!model || !workerRef.current) {
      return Promise.reject(new Error('Сервіс розпізнавання тимчасово недоступний.'));
    }

    const activeWorker = workerHasLoadedModelRef.current ? restartWorker() : workerRef.current;
    if (!options.keepActivity) {
      setActivity('loading-model');
      setProgress(null);
      setProgressSource(null);
      setErrorMessage('');
      setMicNotice('');
      setCanRetry(false);
    }

    return new Promise<'webgpu' | 'wasm'>((resolve, reject) => {
      pendingModelLoadRef.current = { resolve, reject };
      if (!selectedModelCachedRef.current) {
        markModelDownloadPending({
          modelId: model.id,
          repository: model.repository,
          label: model.label,
        });
      }
      const request: WorkerRequest = {
        type: 'load-model',
        modelId: model.id,
        repository: model.repository,
        wasmDtype: model.wasmDtype,
        webgpuDtype: model.webgpuDtype,
        webgpuFp16Dtype: model.webgpuFp16Dtype,
        devicePreference: devicePreferenceRef.current === 'mwex-gpu' ? 'auto' : devicePreferenceRef.current,
        debugLogging: appConfigRef.current?.debugLogging ?? false,
      };
      activeWorker.postMessage(request);
    });
  }

  async function dispatchSamplesToWorker(
    samples: Float32Array,
    options: {
      mode?: 'file' | 'rec';
      transferOwnBuffer?: boolean;
      preservePartials?: boolean;
      timeOffsetSeconds?: number;
      windowDurationSeconds?: number;
      isFinalWindow?: boolean;
      signal?: AbortSignal;
    } = {},
  ) {
    const config = appConfigRef.current;
    const currentCatalog = catalogRef.current;
    const model = currentCatalog?.models.find((item) => item.id === selectedModelIdRef.current);
    if (!model || !config || !workerRef.current) return false;

    if (!ensureNetworkIfNeeded()) return false;

    if (!options.preservePartials) {
      activeHistoryIdRef.current = null;
      filePartialTranscriptRef.current = '';
      filePartialSegmentsRef.current = [];
      setProgress(null);
      setProgressSource(null);
      setTranscript('');
      setTranscriptSegments([]);
      setSegmentDiagnostics(null);
      markFlightOperationStart('file', {
        modelId: model.id,
        platform: deviceProfileRef.current?.platform ?? 'desktop',
        mode: options.mode ?? 'file',
        samplesSec: Number((samples.length / config.audioSampleRate).toFixed(1)),
      });
    }
    setActivity('transcribing');
    setWorkerStatus('Визначення мовленнєвих реплік');
    setErrorMessage('');
    setCanRetry(false);
    setLiveInterimText('');

    const activePlatform = deviceProfileRef.current?.platform ?? 'desktop';
    const activeDevicePref = devicePreferenceRef.current;
    const activeWebGpuAvailable = deviceProfileRef.current?.availableDevicePreferences.includes('webgpu') ?? true;
    const runMode = options.mode ?? 'file';
    const wgpuProfile = shouldUseWgpuWhisperRunner({
      model,
      platform: activePlatform,
      mode: runMode,
      devicePreference: activeDevicePref,
      webgpuAvailable: activeWebGpuAvailable,
    })
      ? (model.wgpuProfile ?? null)
      : null;

    if (wgpuProfile) {
      if (workerHasLoadedModelRef.current) {
        restartWorker();
        setModelReady(false);
        setInferenceDevice(null);
      }

      const timeOffsetSeconds =
        typeof options.timeOffsetSeconds === 'number' && Number.isFinite(options.timeOffsetSeconds)
          ? Math.max(0, options.timeOffsetSeconds)
          : 0;
      const isFinalWindow = options.isFinalWindow !== false;
      const windowDurationSeconds =
        typeof options.windowDurationSeconds === 'number' &&
        Number.isFinite(options.windowDurationSeconds) &&
        options.windowDurationSeconds > 0
          ? options.windowDurationSeconds
          : samples.length / config.audioSampleRate;

      const tVad0 = performance.now();
      const vadRes = segmentSpeechZeroWasm(samples, {
        sampleRate: config.audioSampleRate,
        maxSegmentSec: 28,
        maxMergeGapSec: 1.5,
      });
      recordFlightEvent('vad:done', {
        engine: 'zero-wasm',
        segments: vadRes.segments.length,
        ms: Math.round(performance.now() - tVad0),
      });

      const allCutRegions = vadRes.segments.map((seg) => ({
        start: seg.startSec,
        end: seg.endSec,
        audio: samples.subarray(seg.startSample, seg.endSample),
      }));
      const { segmentsToTranscribe: cutRegions, carryOverOffsetSeconds } = splitTrailingBoundarySegments(
        allCutRegions,
        {
          windowDurationSeconds,
          isFinalWindow,
        },
      );
      const nextWindowStartSeconds =
        carryOverOffsetSeconds !== null ? timeOffsetSeconds + carryOverOffsetSeconds : null;

      if (cutRegions.length === 0) {
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.resolve({ nextWindowStartSeconds, device: 'webgpu' });
          return true;
        }
        setSelectedFile(null);
        setSelectedFileKind(null);
        setFileDuration(null);
        videoProbeRef.current = null;
        setVideoReadyToStart(false);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setCanRetry(false);
        setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
        return true;
      }

      const wgpuSegments = cutRegions.map((region) => ({
        absoluteStart: timeOffsetSeconds + region.start,
        absoluteEnd: timeOffsetSeconds + region.end,
        audio: region.audio,
      }));

      splitAbortRef.current?.abort();
      const wgpuController = new AbortController();
      splitAbortRef.current = wgpuController;
      const onWgpuOuterAbort = () => wgpuController.abort();
      options.signal?.addEventListener('abort', onWgpuOuterAbort, { once: true });

      try {
        recordFlightEvent('wgpu:route', {
          modelId: model.id,
          baseUrl: wgpuProfile.baseUrl,
          segments: wgpuSegments.length,
          windowed: isWindowedVideoRunRef.current,
        });
        let sawWgpuProgress = false;
        const wgpuRes = await runWgpuWhisperSegments({
          profile: wgpuProfile,
          segments: wgpuSegments,
          language: resolvePipelineLanguage(selectedLanguageRef.current),
          signal: wgpuController.signal,
          onStatus: (status) => {
            if (!wgpuController.signal.aborted) setWorkerStatus(status);
          },
          onDownloadProgress: (pct) => {
            if (wgpuController.signal.aborted || sawWgpuProgress) return;
            setProgress(pct);
            setProgressSource('model-download');
          },
          onProgress: (pct) => {
            if (wgpuController.signal.aborted) return;
            sawWgpuProgress = true;
            if (isWindowedVideoRunRef.current && windowProgressRangeRef.current) {
              const range = windowProgressRangeRef.current;
              const displayProgress = computeWindowedGlobalProgress({
                windowStart: range.start,
                windowEnd: range.end,
                totalDuration: range.total,
                localPercent: pct,
                previousProgress: windowedProgressRef.current,
              });
              windowedProgressRef.current = displayProgress;
              setProgress(displayProgress);
              setProgressSource('transcription');
              return;
            }
            setProgress(pct);
            setProgressSource('transcription');
          },
          onPartial: (decoded) => {
            if (wgpuController.signal.aborted) return;
            const piece = decoded.text.trim();
            if (!piece) return;
            filePartialTranscriptRef.current = filePartialTranscriptRef.current
              ? `${filePartialTranscriptRef.current}\n${piece}`
              : piece;
            filePartialSegmentsRef.current = [...filePartialSegmentsRef.current, decoded];
            setTranscript(filePartialTranscriptRef.current);
            setTranscriptSegments(filePartialSegmentsRef.current);
            setResultModelId(model.id);
            setInferenceDevice('webgpu');
            checkpointFileHistory(filePartialTranscriptRef.current, filePartialSegmentsRef.current);
            const relief = computePartialReliefSeconds(piece.length);
            if (relief > 0) setCatBoredomSeconds((current) => Math.max(0, current - relief));
          },
        });

        if (wgpuRes.stopped || wgpuController.signal.aborted) return false;

        setInferenceDevice('webgpu');
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.resolve({ nextWindowStartSeconds, device: 'webgpu' });
          return true;
        }

        const finalText = filePartialTranscriptRef.current.trim();
        const finalSegments = filePartialSegmentsRef.current;
        filePartialTranscriptRef.current = '';
        filePartialSegmentsRef.current = [];
        setTranscript(finalText);
        setTranscriptSegments(finalSegments);
        setResultModelId(model.id);
        setViewingResult(Boolean(finalText));
        if (finalText) {
          checkpointFileHistory(finalText, finalSegments);
        } else {
          setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
        }
        setSelectedFile(null);
        setSelectedFileKind(null);
        setFileDuration(null);
        videoProbeRef.current = null;
        setVideoReadyToStart(false);
        setIsExtractingVideoAudio(false);
        setVideoExtractProgress(null);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setCanRetry(false);
        markFlightOperationEnd('file', 'done', {
          modelId: model.id,
          device: 'webgpu',
          segments: finalSegments.length,
          chars: finalText.length,
        });
        syncFlightLogView();
        void requestPersistentStorage().finally(() => {
          void refreshStorageSummary();
        });
        return true;
      } catch (error) {
        if (wgpuController.signal.aborted || (error instanceof DOMException && error.name === 'AbortError')) {
          return false;
        }
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.reject(error instanceof Error ? error : new Error('Помилка WebGPU-розпізнавання.'));
          return true;
        }
        const savedPartial = checkpointFileHistory(
          filePartialTranscriptRef.current,
          filePartialSegmentsRef.current,
        );
        if (savedPartial) {
          setTranscript(filePartialTranscriptRef.current.trim());
          setTranscriptSegments(filePartialSegmentsRef.current);
          setResultModelId(model.id);
        }
        setActivity('error');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setErrorMessage(
          humanizeProcessingError(
            error instanceof Error ? error.message : 'Не вдалося виконати WebGPU-розпізнавання.',
            { hasPartial: savedPartial },
          ),
        );
        setErrorAction(savedPartial ? 'open-partial' : null);
        setErrorVariant((count) => count + 1);
        setCanRetry(lastActionRef.current !== null);
        markFlightOperationEnd('file', 'error', {
          modelId: model.id,
          savedPartial,
          message: error instanceof Error ? error.message : 'WGPU error',
        });
        syncFlightLogView();
        return false;
      } finally {
        options.signal?.removeEventListener('abort', onWgpuOuterAbort);
        if (splitAbortRef.current === wgpuController) {
          splitAbortRef.current = null;
        }
      }
    }

    // Run Silero NonRealTimeVAD in a disposable Worker and terminate it BEFORE Whisper runs,
    // so iOS WebKit reclaims 100% of Silero's ONNX WASM linear memory before loading Whisper.
    vadAbortRef.current?.abort();
    const vadController = new AbortController();
    vadAbortRef.current = vadController;
    const onOuterAbort = () => vadController.abort();
    options.signal?.addEventListener('abort', onOuterAbort, { once: true });

    let precomputedVad;
    const vadStartedAt = performance.now();
    recordFlightEvent('vad:start', {
      samples: samples.length,
      timeOffset: options.timeOffsetSeconds ?? 0,
    });
    try {
      precomputedVad = await runSileroVadInDisposableWorker(samples, config.audioSampleRate, {
        signal: vadController.signal,
      });
      recordFlightEvent('vad:done', {
        segments: precomputedVad.segments.length,
        ms: Math.round(performance.now() - vadStartedAt),
      });
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return false;
      recordFlightEvent('vad:error', {
        message: error instanceof Error ? error.message : 'VAD error',
      });
      if (!isWindowedVideoRunRef.current) {
        markFlightOperationEnd('file', 'error', { stage: 'vad' });
        syncFlightLogView();
      }
      if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
        const pending = pendingWindowTranscribeRef.current;
        pendingWindowTranscribeRef.current = null;
        pending.reject(error instanceof Error ? error : new Error('Помилка сегментації мовлення (VAD).'));
        return false;
      }
      setActivity('error');
      setProgress(null);
      setProgressSource(null);
      setWorkerStatus('');
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося виконати сегментацію мовлення.');
      setErrorVariant((count) => count + 1);
      setCanRetry(lastActionRef.current !== null);
      return false;
    } finally {
      options.signal?.removeEventListener('abort', onOuterAbort);
      if (vadAbortRef.current === vadController) {
        vadAbortRef.current = null;
      }
    }

    if (vadController.signal.aborted || !workerRef.current) return false;

    const splitProfile = shouldUseSplitWhisperRunner({
      model,
      platform: activePlatform,
      mode: runMode,
      devicePreference: activeDevicePref,
      webgpuAvailable: activeWebGpuAvailable,
    })
      ? resolveSplitModelProfile(model, {
          platform: activePlatform,
          devicePreference: activeDevicePref,
          webgpuAvailable: activeWebGpuAvailable,
        })
      : null;

    if (splitProfile) {
      // Ensure the standard long-lived ASR Worker does not hold another model in RAM concurrently.
      if (workerHasLoadedModelRef.current) {
        restartWorker();
        setModelReady(false);
        setInferenceDevice(null);
      }

      const timeOffsetSeconds =
        typeof options.timeOffsetSeconds === 'number' && Number.isFinite(options.timeOffsetSeconds)
          ? Math.max(0, options.timeOffsetSeconds)
          : 0;
      const isFinalWindow = options.isFinalWindow !== false;
      const windowDurationSeconds =
        typeof options.windowDurationSeconds === 'number' &&
        Number.isFinite(options.windowDurationSeconds) &&
        options.windowDurationSeconds > 0
          ? options.windowDurationSeconds
          : samples.length / config.audioSampleRate;

      const allCutRegions = splitLongSpeechRegions(
        precomputedVad.segments,
        precomputedVad.speechScores,
        {
          maxSeconds: config.chunkDurationSeconds,
          minCutSeconds: config.minSpeechChunkSeconds,
          frameSeconds: precomputedVad.frameSamples / 16_000,
        },
      ).map((region) => {
        const startSample = Math.max(0, Math.round(region.start * config.audioSampleRate));
        const endSample = Math.min(samples.length, Math.round(region.end * config.audioSampleRate));
        return {
          ...region,
          audio: samples.subarray(startSample, endSample),
        };
      });

      const { segmentsToTranscribe: cutRegions, carryOverOffsetSeconds } = splitTrailingBoundarySegments(
        allCutRegions,
        {
          windowDurationSeconds,
          isFinalWindow,
        },
      );
      const nextWindowStartSeconds =
        carryOverOffsetSeconds !== null ? timeOffsetSeconds + carryOverOffsetSeconds : null;

      if (cutRegions.length === 0) {
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.resolve({ nextWindowStartSeconds, device: splitProfile.executionProvider });
          return true;
        }
        setSelectedFile(null);
        setSelectedFileKind(null);
        setFileDuration(null);
        videoProbeRef.current = null;
        setVideoReadyToStart(false);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setCanRetry(false);
        setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
        return true;
      }

      const splitSegments: SplitInputSegment[] = cutRegions.map((region, index) => ({
        id: `seg-${Math.round(timeOffsetSeconds * 1000)}-${index}`,
        start: region.start,
        end: region.end,
        absoluteStart: timeOffsetSeconds + region.start,
        absoluteEnd: timeOffsetSeconds + region.end,
        audio: region.audio,
      }));
      const totalSegmentAudioSeconds = splitSegments.reduce(
        (sum, seg) => sum + Math.max(0.1, seg.end - seg.start),
        0,
      );

      splitAbortRef.current?.abort();
      const splitController = new AbortController();
      splitAbortRef.current = splitController;
      const onSplitOuterAbort = () => splitController.abort();
      options.signal?.addEventListener('abort', onSplitOuterAbort, { once: true });

      if (!selectedModelCachedRef.current) {
        markModelDownloadPending({
          modelId: model.id,
          repository: model.repository,
          label: model.label,
        });
      }

      try {
        const splitNumBeams = resolveNumBeams(decodingQualityRef.current);
        recordFlightEvent('split:route', {
          modelId: model.id,
          encoder: splitProfile.encoderArtifact,
          decoder: splitProfile.decoderArtifact,
          cutRegions: splitSegments.length,
          audioSec: Number(totalSegmentAudioSeconds.toFixed(1)),
          lang: resolvePipelineLanguage(selectedLanguageRef.current) ?? 'auto',
          beams: splitNumBeams,
          windowed: isWindowedVideoRunRef.current,
        });
        let sawSplitTranscriptionProgress = false;
        await runSplitWhisperSegments({
          model,
          profile: splitProfile,
          segments: splitSegments,
          totalAudioSeconds: totalSegmentAudioSeconds,
          fileDurationSeconds: videoProbeRef.current?.durationSeconds ?? fileDuration ?? totalSegmentAudioSeconds,
          language: resolvePipelineLanguage(selectedLanguageRef.current),
          numBeams: splitNumBeams,
          isIos: activePlatform === 'ios',
          signal: splitController.signal,
          onTrace: (event, data) => {
            recordFlightEvent(event, data);
          },
          onStatus: (status) => {
            if (!splitController.signal.aborted) {
              setWorkerStatus(status);
            }
          },
          onProgress: (pct, source) => {
            if (splitController.signal.aborted) return;
            if (source === 'model-download') {
              // Never overwrite active global transcription progress with a cached artifact's download event.
              if (sawSplitTranscriptionProgress) return;
              if (isWindowedVideoRunRef.current) {
                windowedSawModelDownloadRef.current = true;
              }
              setProgress(pct);
              setProgressSource('model-download');
              return;
            }
            sawSplitTranscriptionProgress = true;
            if (isWindowedVideoRunRef.current && windowProgressRangeRef.current) {
              const range = windowProgressRangeRef.current;
              const displayProgress = computeWindowedGlobalProgress({
                windowStart: range.start,
                windowEnd: range.end,
                totalDuration: range.total,
                localPercent: pct,
                previousProgress: windowedProgressRef.current,
              });
              windowedProgressRef.current = displayProgress;
              setProgress(displayProgress);
              setProgressSource('transcription');
              return;
            }
            setProgress(pct);
            setProgressSource('transcription');
          },
          onSegmentDecoded: (decoded) => {
            if (splitController.signal.aborted) return;
            const piece = decoded.text.trim();
            if (!piece) return;
            filePartialTranscriptRef.current = filePartialTranscriptRef.current
              ? `${filePartialTranscriptRef.current}\n${piece}`
              : piece;
            const nextSeg: TranscriptSegment = {
              start: decoded.start,
              end: decoded.end,
              text: piece,
              language: decoded.language,
            };
            filePartialSegmentsRef.current = [...filePartialSegmentsRef.current, nextSeg];
            setTranscript(filePartialTranscriptRef.current);
            setTranscriptSegments(filePartialSegmentsRef.current);
            setResultModelId(model.id);
            setInferenceDevice(splitProfile.executionProvider);
            // Persist to History BEFORE the orchestrator deletes the OPFS hidden state.
            checkpointFileHistory(filePartialTranscriptRef.current, filePartialSegmentsRef.current);
            const relief = computePartialReliefSeconds(piece.length);
            if (relief > 0) {
              setCatBoredomSeconds((current) => Math.max(0, current - relief));
            }
          },
        });

        clearPendingModelDownload();
        setInferenceDevice(splitProfile.executionProvider);

        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.resolve({ nextWindowStartSeconds, device: splitProfile.executionProvider });
          return true;
        }

        const finalText = filePartialTranscriptRef.current.trim();
        const finalSegments = filePartialSegmentsRef.current;
        filePartialTranscriptRef.current = '';
        filePartialSegmentsRef.current = [];
        setTranscript(finalText);
        setTranscriptSegments(finalSegments);
        setResultModelId(model.id);
        setViewingResult(Boolean(finalText));
        if (finalText) {
          checkpointFileHistory(finalText, finalSegments);
        } else {
          setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
        }
        setSelectedFile(null);
        setSelectedFileKind(null);
        setFileDuration(null);
        videoProbeRef.current = null;
        setVideoReadyToStart(false);
        setIsExtractingVideoAudio(false);
        setVideoExtractProgress(null);
        setActivity('idle');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        setCanRetry(false);
        markFlightOperationEnd('file', 'done', {
          modelId: model.id,
          segments: finalSegments.length,
          chars: finalText.length,
        });
        syncFlightLogView();
        void requestPersistentStorage().finally(() => {
          void refreshStorageSummary();
        });
        return true;
      } catch (error) {
        clearPendingModelDownload();
        if (
          splitController.signal.aborted ||
          (error instanceof DOMException && error.name === 'AbortError') ||
          classifySplitError(error).kind === 'abort'
        ) {
          return false;
        }
        if (isWindowedVideoRunRef.current && pendingWindowTranscribeRef.current) {
          const pending = pendingWindowTranscribeRef.current;
          pendingWindowTranscribeRef.current = null;
          pending.reject(error instanceof Error ? error : new Error('Помилка роздільного розпізнавання.'));
          return true;
        }
        const savedPartial = checkpointFileHistory(
          filePartialTranscriptRef.current,
          filePartialSegmentsRef.current,
        );
        if (savedPartial) {
          setTranscript(filePartialTranscriptRef.current.trim());
          setTranscriptSegments(filePartialSegmentsRef.current);
          setResultModelId(model.id);
        }
        const rawMessage = error instanceof Error ? error.message : 'Помилка роздільного розпізнавання.';
        markFlightOperationEnd('file', 'error', {
          modelId: model.id,
          savedPartial,
          message: rawMessage,
        });
        syncFlightLogView();
        setActivity('error');
        setProgress(null);
        setProgressSource(null);
        setWorkerStatus('');
        const suggestCpuFallback = isHybridGpuSplitProfile(splitProfile) && activeDevicePref !== 'wasm';
        const baseErrorText = humanizeProcessingError(rawMessage, { hasPartial: savedPartial });
        setErrorMessage(suggestCpuFallback ? appendCpuFallbackRecommendation(baseErrorText) : baseErrorText);
        setErrorAction(suggestCpuFallback ? 'switch-to-cpu' : savedPartial ? 'open-partial' : null);
        setErrorVariant((count) => count + 1);
        setCanRetry(lastActionRef.current !== null);
        void refreshStorageSummary();
        return true;
      } finally {
        options.signal?.removeEventListener('abort', onSplitOuterAbort);
        if (splitAbortRef.current === splitController) {
          splitAbortRef.current = null;
        }
      }
    }

    const activeWorker = !modelReadyRef.current && workerHasLoadedModelRef.current
      ? restartWorker()
      : workerRef.current;

    const transferable = options.transferOwnBuffer ? samples : samples.slice();
    const request: WorkerRequest = {
      type: 'transcribe',
      modelId: model.id,
      repository: model.repository,
      wasmDtype: model.wasmDtype,
      webgpuDtype: model.webgpuDtype,
      webgpuFp16Dtype: model.webgpuFp16Dtype,
      devicePreference: devicePreferenceRef.current === 'mwex-gpu' ? 'auto' : devicePreferenceRef.current,
      samples: transferable,
      sampleRate: config.audioSampleRate,
      language: resolvePipelineLanguage(selectedLanguageRef.current),
      chunkLengthSeconds: config.chunkDurationSeconds,
      strideLengthSeconds: config.chunkStrideSeconds,
      minSpeechChunkSeconds: config.minSpeechChunkSeconds,
      precomputedVad,
      timeOffsetSeconds: options.timeOffsetSeconds,
      windowDurationSeconds: options.windowDurationSeconds,
      isFinalWindow: options.isFinalWindow,
      numBeams: resolveNumBeams(decodingQualityRef.current),
      debugLogging: config.debugLogging,
    };

    if (!modelReadyRef.current && !selectedModelCachedRef.current) {
      markModelDownloadPending({
        modelId: model.id,
        repository: model.repository,
        label: model.label,
      });
    }
    activeWorker.postMessage(request, [transferable.buffer]);
    return true;
  }

  async function processWindowedVideoFile(
    file: File,
    probe: {
      durationSeconds: number;
      canStreamDecode: boolean;
      canSlicePackets?: boolean;
      audioCodec?: string | null;
    },
    options: { isAudioFile?: boolean } = {},
  ) {
    const isAudioFile = Boolean(options.isAudioFile);
    const config = appConfigRef.current;
    if (!config || !workerRef.current) return;
    if (!ensureNetworkIfNeeded()) return;

    const sessionId = ++fileSessionIdRef.current;
    const abortController = new AbortController();
    videoExtractAbortRef.current = abortController;

    lastActionRef.current = 'file';
    lastFileRef.current = file;
    lastRecordedSamplesRef.current = null;
    activeHistoryIdRef.current = null;
    filePartialTranscriptRef.current = '';
    filePartialSegmentsRef.current = [];
    setSelectedFileName(file.name);
    setResultSourceName(file.name);
    resultSourceNameRef.current = file.name;
    setActivity('transcribing');
    setProgress(null);
    setProgressSource(null);
    setWorkerStatus(isAudioFile ? 'Читаю аудіо…' : 'Витягую аудіодоріжку…');
    setErrorMessage('');
    setErrorAction(null);
    setMicNotice('');
    setCanRetry(false);
    setTranscript('');
    setTranscriptSegments([]);
    setSegmentDiagnostics(null);
    setLiveInterimText('');

    // Allow React to unmount the hidden <audio>/<video> preview element and revoke its Object URL
    // so iOS Safari frees media decoder buffers before extraction/Whisper start.
    await new Promise((resolve) => window.setTimeout(resolve, 40));
    if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;

    const { extractVideoAudioWindow, extractFullVideoAudioFallback } = await import(
      '../features/transcription/videoAudioExtract'
    );

    const canWindowedStream = probe.canStreamDecode || Boolean(probe.canSlicePackets);
    if (!canWindowedStream) {
      // Fallback path when browser lacks both WebCodecs AudioDecoder and packet-slicing for this codec
      try {
        const samples = isAudioFile
          ? await decodeAndResampleAudio(file, config.audioSampleRate)
          : await extractFullVideoAudioFallback(file, config.audioSampleRate, {
              signal: abortController.signal,
            });
        if (fileSessionIdRef.current !== sessionId) return;
        videoExtractAbortRef.current = null;
        await dispatchSamplesToWorker(samples, {
          transferOwnBuffer: true,
          signal: abortController.signal,
        });
      } catch (error) {
        if (fileSessionIdRef.current !== sessionId) return;
        if (error instanceof DOMException && error.name === 'AbortError') return;
        videoExtractAbortRef.current = null;
        setActivity('error');
        setProgress(null);
        setProgressSource(null);
        setErrorMessage(
          error instanceof Error
            ? error.message
            : isAudioFile
              ? 'Не вдалося розпізнати цей аудіофайл.'
              : 'Не вдалося витягти аудіо з цього відеофайлу.',
        );
        setErrorVariant((count) => count + 1);
        setCanRetry(true);
      }
      return;
    }

    const preferPacketSlice = !probe.canStreamDecode && Boolean(probe.canSlicePackets);
    const allowPacketSliceFallback = Boolean(probe.canSlicePackets);
    const activeWindowModel = catalogRef.current?.models.find((m) => m.id === selectedModelIdRef.current) ?? null;
    const willUseSplitForWindowedRun = shouldUseSplitWhisperRunner({
      model: activeWindowModel,
      platform: deviceProfileRef.current?.platform ?? 'desktop',
      mode: 'file',
      devicePreference: devicePreferenceRef.current,
      webgpuAvailable: deviceProfileRef.current?.availableDevicePreferences.includes('webgpu') ?? true,
    });
    const windowSeconds = willUseSplitForWindowedRun
      ? resolveSplitStreamingWindowSeconds(probe.durationSeconds)
      : resolveStreamingWindowSeconds(deviceProfile?.platform ?? 'desktop');

    isWindowedVideoRunRef.current = true;
    windowedProgressRef.current = 1;
    windowedSawModelDownloadRef.current = false;
    markFlightOperationStart('file', {
      modelId: selectedModelIdRef.current,
      platform: deviceProfileRef.current?.platform ?? 'desktop',
      windowed: true,
      durationSec: Number(probe.durationSeconds.toFixed(1)),
      fileMB: Number((file.size / (1024 * 1024)).toFixed(1)),
    });
    setIsWindowedRun(true);
    setWindowedCompletedAudioSeconds(0);
    setWindowedTotalAudioSeconds(probe.durationSeconds);
    setWindowedTimingSamples([]);
    setProgress(1);
    setProgressSource('transcription');

    let currentWindowInterruptedByHidden =
      typeof document !== 'undefined' && document.visibilityState !== 'visible';
    const handleRunVisibilityChange = () => {
      if (typeof document !== 'undefined' && document.visibilityState !== 'visible') {
        currentWindowInterruptedByHidden = true;
      }
    };
    if (typeof document !== 'undefined') {
      document.addEventListener('visibilitychange', handleRunVisibilityChange);
    }

    try {
      let cursor = 0;
      let windowsProcessedSinceRecycle = 0;
      const totalDuration = probe.durationSeconds;
      const activePlatform = deviceProfile?.platform ?? 'desktop';

      while (cursor < totalDuration) {
        if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;

        const range = planNextWindowRange({
          cursorSeconds: cursor,
          totalDurationSeconds: totalDuration,
          windowSeconds,
        });
        windowProgressRangeRef.current = {
          start: range.startSeconds,
          end: range.endSeconds,
          total: totalDuration,
        };
        const floorProgress = computeWindowedGlobalProgress({
          windowStart: range.startSeconds,
          windowEnd: range.endSeconds,
          totalDuration,
          localPercent: 0,
          previousProgress: windowedProgressRef.current,
        });
        windowedProgressRef.current = floorProgress;
        setProgress(floorProgress);
        setProgressSource('transcription');

        const partialCountBeforeWindow = filePartialSegmentsRef.current.length;
        const windowStartedAt = performance.now();
        currentWindowInterruptedByHidden =
          typeof document !== 'undefined' && document.visibilityState !== 'visible';
        windowedSawModelDownloadRef.current = false;
        let windowResult: { nextWindowStartSeconds: number | null; device: 'webgpu' | 'wasm' } | null = null;

        for (let attempt = 0; attempt < 2; attempt += 1) {
          try {
            const windowSamples = await extractVideoAudioWindow(file, {
              startSeconds: range.startSeconds,
              endSeconds: range.endSeconds,
              targetSampleRate: config.audioSampleRate,
              preferPacketSlice,
              allowPacketSliceFallback,
              signal: abortController.signal,
            });
            if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;

            if (windowSamples.length === 0) {
              windowResult = { nextWindowStartSeconds: range.endSeconds, device: inferenceDeviceRef.current ?? 'wasm' };
              break;
            }

            windowResult = await new Promise<{
              nextWindowStartSeconds: number | null;
              device: 'webgpu' | 'wasm';
            }>((resolve, reject) => {
              pendingWindowTranscribeRef.current = { resolve, reject };
              void dispatchSamplesToWorker(windowSamples, {
                transferOwnBuffer: true,
                preservePartials: true,
                timeOffsetSeconds: range.startSeconds,
                windowDurationSeconds: range.endSeconds - range.startSeconds,
                isFinalWindow: range.isFinalWindow,
                signal: abortController.signal,
              }).then((dispatched) => {
                if (!dispatched && pendingWindowTranscribeRef.current) {
                  pendingWindowTranscribeRef.current = null;
                  reject(new DOMException('Операцію скасовано.', 'AbortError'));
                }
              });
            });
            break;
          } catch (windowError) {
            if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;
            if (windowError instanceof DOMException && windowError.name === 'AbortError') throw windowError;
            const errMsg = windowError instanceof Error ? windowError.message : '';
            if (
              attempt === 0 &&
              isFatalWasmMemoryError(errMsg) &&
              classifySplitError(windowError).kind !== 'session-init-oom'
            ) {
              // Roll back any partial segments emitted mid-window before retrying cleanly
              if (filePartialSegmentsRef.current.length > partialCountBeforeWindow) {
                const rolledBack = filePartialSegmentsRef.current.slice(0, partialCountBeforeWindow);
                filePartialSegmentsRef.current = rolledBack;
                filePartialTranscriptRef.current = rolledBack.map((seg) => seg.text).join('\n');
                setTranscript(filePartialTranscriptRef.current);
                setTranscriptSegments(rolledBack);
                checkpointFileHistory(filePartialTranscriptRef.current, rolledBack, file.name);
              }
              if (workerHasLoadedModelRef.current) {
                restartWorker();
                setModelReady(false);
                setInferenceDevice(null);
              }
              windowsProcessedSinceRecycle = 0;
              await new Promise((resolve) => window.setTimeout(resolve, 250));
              if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;
              continue;
            }
            throw windowError;
          }
        }

        if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;

        if (range.isFinalWindow) break;
        const proposedNext = windowResult?.nextWindowStartSeconds ?? range.endSeconds;
        // Safety guard: guarantee forward progress even on unexpected timestamp edges
        cursor = proposedNext > range.startSeconds + 0.5 ? proposedNext : range.endSeconds;

        const completedAudio = Math.min(totalDuration, cursor);
        const completedProgress = computeWindowedGlobalProgress({
          windowStart: completedAudio,
          windowEnd: completedAudio,
          totalDuration,
          localPercent: 0,
          previousProgress: windowedProgressRef.current,
        });
        windowedProgressRef.current = completedProgress;
        setProgress(completedProgress);
        setWindowedCompletedAudioSeconds(completedAudio);
        const windowAudioAdvance = Math.max(0, cursor - range.startSeconds);
        const windowWallSeconds = Math.max(0, (performance.now() - windowStartedAt) / 1000);
        if (!windowedSawModelDownloadRef.current && windowAudioAdvance > 0 && windowWallSeconds > 0) {
          setWindowedTimingSamples((prev) => [
            ...prev.slice(-11),
            {
              audioSeconds: windowAudioAdvance,
              wallSeconds: windowWallSeconds,
              interruptedByHidden: currentWindowInterruptedByHidden,
            },
          ]);
        }

        windowsProcessedSinceRecycle += 1;
        if (
          workerHasLoadedModelRef.current &&
          shouldRecycleAsrWorker({ platform: activePlatform, windowsProcessed: windowsProcessedSinceRecycle })
        ) {
          // Periodically recycle the long-lived ASR Worker on mobile/iOS between windows
          // so fragmented ONNX WASM linear memory is reclaimed before hitting WebKit's OOM ceiling.
          windowsProcessedSinceRecycle = 0;
          restartWorker();
          setModelReady(false);
          setInferenceDevice(null);
          await new Promise((resolve) => window.setTimeout(resolve, 200));
        }
      }

      if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;

      const finalText = filePartialTranscriptRef.current.trim();
      const finalSegments = filePartialSegmentsRef.current;
      filePartialTranscriptRef.current = '';
      filePartialSegmentsRef.current = [];
      setTranscript(finalText);
      setTranscriptSegments(finalSegments);
      setResultModelId(selectedModelIdRef.current);
      setViewingResult(Boolean(finalText));
      if (finalText) {
        checkpointFileHistory(finalText, finalSegments, file.name);
      } else {
        setMicNotice('Мовлення не розпізнано — спробуйте інший запис або повторіть.');
      }
      setSelectedFile(null);
      setSelectedFileKind(null);
      setFileDuration(null);
      videoProbeRef.current = null;
      setVideoReadyToStart(false);
      setActivity('idle');
      setProgress(null);
      setProgressSource(null);
      setWorkerStatus('');
      setCanRetry(false);
      markFlightOperationEnd('file', 'done', {
        modelId: selectedModelIdRef.current,
        windowed: true,
        segments: finalSegments.length,
        chars: finalText.length,
      });
      syncFlightLogView();
      void refreshStorageSummary();
    } catch (error) {
      if (fileSessionIdRef.current !== sessionId || abortController.signal.aborted) return;
      if (error instanceof DOMException && error.name === 'AbortError') return;
      const savedPartial = checkpointFileHistory(
        filePartialTranscriptRef.current,
        filePartialSegmentsRef.current,
        file.name,
      );
      if (savedPartial) {
        setTranscript(filePartialTranscriptRef.current.trim());
        setTranscriptSegments(filePartialSegmentsRef.current);
        setResultModelId(selectedModelIdRef.current);
      }
      const rawMessage =
        error instanceof Error
          ? error.message
          : isAudioFile
            ? 'Не вдалося розпізнати цей аудіофайл.'
            : 'Не вдалося розпізнати це відео.';
      markFlightOperationEnd('file', 'error', {
        modelId: selectedModelIdRef.current,
        windowed: true,
        savedPartial,
        message: rawMessage,
      });
      syncFlightLogView();
      setActivity('error');
      setProgress(null);
      setProgressSource(null);
      setWorkerStatus('');
      const activeModelForError = catalogRef.current?.models.find((m) => m.id === selectedModelIdRef.current);
      const activeSplitProfileForError = resolveSplitModelProfile(activeModelForError, {
        platform: deviceProfileRef.current?.platform ?? 'desktop',
        devicePreference: devicePreferenceRef.current,
        webgpuAvailable: deviceProfileRef.current?.availableDevicePreferences.includes('webgpu') ?? true,
      });
      const suggestCpuFallback =
        isHybridGpuSplitProfile(activeSplitProfileForError) && devicePreferenceRef.current !== 'wasm';
      const baseErrorText = humanizeProcessingError(rawMessage, { hasPartial: savedPartial });
      setErrorMessage(suggestCpuFallback ? appendCpuFallbackRecommendation(baseErrorText) : baseErrorText);
      setErrorAction(suggestCpuFallback ? 'switch-to-cpu' : savedPartial ? 'open-partial' : null);
      setErrorVariant((count) => count + 1);
      setCanRetry(true);
    } finally {
      if (typeof document !== 'undefined') {
        document.removeEventListener('visibilitychange', handleRunVisibilityChange);
      }
      isWindowedVideoRunRef.current = false;
      windowProgressRangeRef.current = null;
      windowedProgressRef.current = null;
      windowedSawModelDownloadRef.current = false;
      pendingWindowTranscribeRef.current = null;
      videoExtractAbortRef.current = null;
      setIsWindowedRun(false);
      setWindowedCompletedAudioSeconds(0);
      setWindowedTotalAudioSeconds(0);
      setWindowedTimingSamples([]);
    }
  }

  async function processAudioFile(file: File) {
    const config = appConfigRef.current;
    if (!config || !workerRef.current) return;

    if (!modelCapabilities.supportsFile) return;

    if (!isSupportedMediaFile(file)) {
      setErrorMessage('Виберіть аудіо- або відеофайл у форматі, який підтримує браузер.');
      setCanRetry(false);
      setActivity('error');
      return;
    }

    if (isVideoFile(file)) {
      const existingProbe = videoProbeRef.current;
      if (existingProbe) {
        await processWindowedVideoFile(file, existingProbe);
        return;
      }
      try {
        const { probeVideoFile } = await import('../features/transcription/videoAudioExtract');
        const freshProbe = await probeVideoFile(file);
        videoProbeRef.current = freshProbe;
        await processWindowedVideoFile(file, freshProbe);
      } catch (error) {
        setActivity('error');
        setErrorMessage(error instanceof Error ? error.message : 'Не вдалося прочитати цей відеофайл.');
        setErrorVariant((count) => count + 1);
        setCanRetry(true);
      }
      return;
    }

    const needsWindowedAudio = shouldUseWindowedAudioDecoding({
      durationSeconds: fileDuration ?? 0,
      fileSizeBytes: file.size,
    });
    const isMobilePlatform = deviceProfile?.platform === 'ios' || deviceProfile?.platform === 'android';

    if (needsWindowedAudio) {
      lastActionRef.current = 'file';
      lastFileRef.current = file;
      lastRecordedSamplesRef.current = null;
      if (!ensureNetworkIfNeeded()) return;
      const probeSessionId = ++fileSessionIdRef.current;
      const probeAbortController = new AbortController();
      videoExtractAbortRef.current = probeAbortController;
      try {
        setActivity('preparing-audio');
        setWorkerStatus('Читаю аудіо…');
        setErrorMessage('');
        setCanRetry(false);
        // Let React unmount the hidden <audio> preview and revoke its Object URL before probing on iOS
        await new Promise((resolve) => window.setTimeout(resolve, 40));
        if (fileSessionIdRef.current !== probeSessionId || probeAbortController.signal.aborted) return;
        const { probeMediaAudio } = await import('../features/transcription/videoAudioExtract');
        const audioProbe = await probeMediaAudio(file, {
          isAudioFile: true,
          knownDurationSeconds: fileDuration,
          signal: probeAbortController.signal,
        });
        if (fileSessionIdRef.current !== probeSessionId || probeAbortController.signal.aborted) return;
        videoExtractAbortRef.current = null;
        if (audioProbe.durationSeconds > 0 && (audioProbe.canStreamDecode || audioProbe.canSlicePackets)) {
          setFileDuration(audioProbe.durationSeconds);
          await processWindowedVideoFile(file, audioProbe, { isAudioFile: true });
          return;
        }
        if (isMobilePlatform) {
          setActivity('error');
          setProgress(null);
          setProgressSource(null);
          setWorkerStatus('');
          setErrorMessage(
            'Цей довгий аудіофайл не вдалося читати частинами на телефоні. Спробуйте формат MP3 або M4A.',
          );
          setErrorVariant((count) => count + 1);
          setCanRetry(true);
          return;
        }
      } catch (error) {
        if (fileSessionIdRef.current !== probeSessionId || probeAbortController.signal.aborted) return;
        if (error instanceof DOMException && error.name === 'AbortError') return;
        videoExtractAbortRef.current = null;
        if (isMobilePlatform) {
          setActivity('error');
          setProgress(null);
          setProgressSource(null);
          setWorkerStatus('');
          setErrorMessage(
            error instanceof Error
              ? error.message
              : 'Цей довгий аудіофайл не вдалося відкрити частинами на телефоні.',
          );
          setErrorVariant((count) => count + 1);
          setCanRetry(true);
          return;
        }
        // Desktop fallback to full native decodeAudioData for formats Mediabunny cannot parse.
      }
    }

    lastActionRef.current = 'file';
    lastFileRef.current = file;
    lastRecordedSamplesRef.current = null;

    if (!ensureNetworkIfNeeded()) return;

    const sessionId = ++fileSessionIdRef.current;
    filePartialTranscriptRef.current = '';
    filePartialSegmentsRef.current = [];
    setSelectedFileName(file.name);
    setResultSourceName(file.name);
    resultSourceNameRef.current = file.name;
    setActivity('preparing-audio');
    setProgress(null);
    setProgressSource(null);
    setErrorMessage('');
    setMicNotice('');
    setCanRetry(false);
    setTranscript('');
    setTranscriptSegments([]);
    setSegmentDiagnostics(null);
    setLiveInterimText('');

    try {
      const samples = await decodeAndResampleAudio(file, config.audioSampleRate);
      if (fileSessionIdRef.current !== sessionId) return;
      await dispatchSamplesToWorker(samples, { transferOwnBuffer: true });
    } catch (error) {
      if (fileSessionIdRef.current !== sessionId) return;
      setActivity('error');
      setProgress(null);
      setProgressSource(null);
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося прочитати цей файл.');
      setErrorVariant((count) => count + 1);
      setCanRetry(true);
    }
  }

  function cancelPendingVideoExtraction() {
    filePrepIdRef.current += 1;
    videoExtractAbortRef.current?.abort();
    videoExtractAbortRef.current = null;
    videoProbeRef.current = null;
    setVideoReadyToStart(false);
    setIsExtractingVideoAudio(false);
    setVideoExtractProgress(null);
  }

  async function handleFileChange(file: File | undefined) {
    // Cancelling the file picker must leave the current state completely untouched.
    if (!file) return;
    if (isBusy) return;

    if (!modelCapabilities.supportsFile) return;

    if (!isSupportedMediaFile(file)) {
      setErrorMessage('Виберіть аудіо- або відеофайл у форматі, який підтримує браузер.');
      setCanRetry(false);
      return;
    }

    cancelPendingVideoExtraction();
    const prepId = filePrepIdRef.current;
    setErrorMessage('');
    setMicNotice('');
    setCanRetry(false);

    if (isVideoFile(file)) {
      const abortController = new AbortController();
      videoExtractAbortRef.current = abortController;

      setSelectedFile(file);
      setSelectedFileKind('video');
      setSelectedFileName(file.name);
      setFileDuration(null);
      setViewingResult(false);
      setIsExtractingVideoAudio(true);
      setVideoExtractProgress(null);
      setVideoReadyToStart(false);
      if (activity === 'error') {
        setActivity('idle');
      }

      try {
        const { probeVideoFile } = await import('../features/transcription/videoAudioExtract');
        const probe = await probeVideoFile(file, { signal: abortController.signal });
        if (filePrepIdRef.current !== prepId) return;
        videoExtractAbortRef.current = null;
        videoProbeRef.current = probe;
        setVideoReadyToStart(true);
        setFileDuration(probe.durationSeconds);
        setIsExtractingVideoAudio(false);
        setVideoExtractProgress(null);
      } catch (error) {
        if (filePrepIdRef.current !== prepId) return;
        if (error instanceof DOMException && error.name === 'AbortError') return;
        videoExtractAbortRef.current = null;
        videoProbeRef.current = null;
        setSelectedFile(null);
        setSelectedFileKind(null);
        setSelectedFileName('');
        setFileDuration(null);
        setVideoReadyToStart(false);
        setIsExtractingVideoAudio(false);
        setVideoExtractProgress(null);
        setErrorMessage(error instanceof Error ? error.message : 'Не вдалося прочитати аудіодоріжку цього відеофайлу.');
      }
      return;
    }

    try {
      const duration = await readAudioDuration(file);
      if (filePrepIdRef.current !== prepId) return;
      setSelectedFile(file);
      setSelectedFileKind('audio');
      setSelectedFileName(file.name);
      setFileDuration(duration);
      setViewingResult(false);
      if (activity === 'error') {
        setActivity('idle');
      }
    } catch (error) {
      if (filePrepIdRef.current !== prepId) return;
      setSelectedFile(null);
      setSelectedFileKind(null);
      setSelectedFileName('');
      setFileDuration(null);
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося прочитати цей аудіофайл.');
    }
  }

  async function handleStartFileTranscription() {
    if (!modelCapabilities.supportsFile) return;
    if (!selectedFile || isBusy || isExtractingVideoAudio) return;
    if (selectedFileKind === 'video' && !videoProbeRef.current) return;
    await processAudioFile(selectedFile);
  }

  function stopFileTranscription() {
    if (!isProcessing || activity === 'clearing-cache') return;
    fileSessionIdRef.current += 1;
    videoExtractAbortRef.current?.abort();
    videoExtractAbortRef.current = null;
    vadAbortRef.current?.abort();
    vadAbortRef.current = null;
    splitAbortRef.current?.abort();
    splitAbortRef.current = null;
    markFlightOperationEnd('file', 'stopped', { modelId: selectedModelIdRef.current });
    syncFlightLogView();
    isWindowedVideoRunRef.current = false;
    windowProgressRangeRef.current = null;
    windowedProgressRef.current = null;
    windowedSawModelDownloadRef.current = false;
    setIsWindowedRun(false);
    setWindowedCompletedAudioSeconds(0);
    setWindowedTotalAudioSeconds(0);
    setWindowedTimingSamples([]);

    const pendingDownload = consumePendingModelDownload();
    restartWorker();
    setModelReady(false);
    setInferenceDevice(null);

    if (pendingDownload?.repository && !selectedModelCachedRef.current) {
      void purgeModelRepositoryFromCache(pendingDownload.repository).finally(() => {
        void refreshStorageSummary();
      });
    } else {
      clearPendingModelDownload();
    }

    const outcome = resolveStopTranscriptionOutcome({
      partialText: filePartialTranscriptRef.current,
      partialSegments: filePartialSegmentsRef.current,
    });
    filePartialTranscriptRef.current = '';
    filePartialSegmentsRef.current = [];

    setProgress(null);
    setProgressSource(null);
    setWorkerStatus('');
    setErrorMessage('');
    setCanRetry(false);
    setActivity('idle');

    if (outcome.hasPartial) {
      setTranscript(outcome.text);
      setTranscriptSegments(outcome.segments);
      setResultModelId(selectedModelIdRef.current);
      setViewingResult(true);
      checkpointFileHistory(outcome.text, outcome.segments, 'Файл');
      setSelectedFile(null);
      setSelectedFileKind(null);
      setFileDuration(null);
      cancelPendingVideoExtraction();
      setMicNotice(outcome.notice);
      return;
    }

    setViewingResult(false);
    setMicNotice(outcome.notice);
  }

  function clearSelectedFile() {
    cancelPendingVideoExtraction();
    setSelectedFile(null);
    setSelectedFileKind(null);
    setSelectedFileName('');
    setFileDuration(null);
    setErrorMessage('');
  }

  function startNewSession() {
    // Preserve previous transcript/segments in memory so user can return if clicked accidentally.
    cancelPendingVideoExtraction();
    setViewingResult(false);
    setSelectedFile(null);
    setSelectedFileKind(null);
    setSelectedFileName('');
    setFileDuration(null);
    setErrorMessage('');
    setErrorAction(null);
    setMicNotice('');
    setCanRetry(false);
    setProgress(null);
    setProgressSource(null);
    if (activity === 'error') {
      setActivity('idle');
    }
  }

  function returnToResult() {
    if (!transcript) return;
    cancelPendingVideoExtraction();
    setSelectedFile(null);
    setSelectedFileKind(null);
    setFileDuration(null);
    setViewingResult(true);
    setErrorMessage('');
    setErrorAction(null);
    setMicNotice('');
    if (activity === 'error') {
      setActivity('idle');
    }
  }

  function handleLoadModel() {
    if (!selectedModel || !workerRef.current) return;
    if (!isOnlineRef.current && !selectedModelCachedRef.current) {
      setErrorMessage(OFFLINE_NEEDS_NETWORK_MESSAGE);
      setActivity('error');
      return;
    }

    const activePlatform = deviceProfileRef.current?.platform ?? 'desktop';
    const activeDevicePref = devicePreferenceRef.current;
    const activeWebGpuAvailable = deviceProfileRef.current?.availableDevicePreferences.includes('webgpu') ?? true;
    const splitProfile = shouldUseSplitWhisperRunner({
      model: selectedModel,
      platform: activePlatform,
      mode: 'file',
      devicePreference: activeDevicePref,
      webgpuAvailable: activeWebGpuAvailable,
    })
      ? resolveSplitModelProfile(selectedModel, {
          platform: activePlatform,
          devicePreference: activeDevicePref,
          webgpuAvailable: activeWebGpuAvailable,
        })
      : null;

    if (splitProfile) {
      splitAbortRef.current?.abort();
      const abortController = new AbortController();
      splitAbortRef.current = abortController;
      setActivity('loading-model');
      setProgress(1);
      setProgressSource('model-download');
      setWorkerStatus('');
      setErrorMessage('');
      setMicNotice('');
      setCanRetry(false);
      if (!selectedModelCachedRef.current) {
        markModelDownloadPending({
          modelId: selectedModel.id,
          repository: selectedModel.repository,
          label: selectedModel.label,
        });
      }
      markFlightOperationStart('preload', {
        modelId: selectedModel.id,
        platform: activePlatform,
        encoder: splitProfile.encoderArtifact,
        decoder: splitProfile.decoderArtifact,
      });

      void preloadSplitModelArtifacts(selectedModel, splitProfile, {
        signal: abortController.signal,
        onProgress: (pct) => {
          if (!abortController.signal.aborted) {
            setProgress(pct);
            setProgressSource('model-download');
          }
        },
      })
        .then(async () => {
          if (abortController.signal.aborted) return;
          clearPendingModelDownload();
          markFlightOperationEnd('preload', 'done', { modelId: selectedModel.id });
          syncFlightLogView();
          await requestPersistentStorage().catch(() => false);
          await refreshStorageSummary();
          setProgress(null);
          setProgressSource(null);
          setWorkerStatus('');
          setActivity('idle');
        })
        .catch((error) => {
          clearPendingModelDownload();
          if (
            abortController.signal.aborted ||
            (error instanceof DOMException && error.name === 'AbortError')
          ) {
            return;
          }
          markFlightOperationEnd('preload', 'error', {
            modelId: selectedModel.id,
            message: error instanceof Error ? error.message : 'preload error',
          });
          syncFlightLogView();
          if (!selectedModelCachedRef.current) {
            void purgeModelRepositoryFromCache(selectedModel.repository).finally(() => {
              void refreshStorageSummary();
            });
          } else {
            void refreshStorageSummary();
          }
          setActivity('error');
          setProgress(null);
          setProgressSource(null);
          setWorkerStatus('');
          setErrorMessage(
            error instanceof Error ? error.message : 'Не вдалося завантажити файли моделі.',
          );
          setErrorVariant((count) => count + 1);
          setCanRetry(false);
        })
        .finally(() => {
          if (splitAbortRef.current === abortController) {
            splitAbortRef.current = null;
          }
        });
      return;
    }

    void ensureModelLoadedInWorker().catch(() => {});
  }

  async function handleFullReset() {
    if (isBusy) return;
    if (!confirmFullReset) {
      setConfirmFullReset(true);
      return;
    }

    setConfirmFullReset(false);
    setActivity('clearing-cache');
    setProgress(null);
    setProgressSource(null);
    setErrorMessage('');
    setMicNotice('');
    setCanRetry(false);

    try {
      clearPendingModelDownload();
      restartWorker();
      const result = await resetAllOfflineStorage();
      setModelReady(false);
      setInferenceDevice(null);
      lastFileRef.current = null;
      lastRecordedSamplesRef.current = null;
      lastActionRef.current = null;
      setSelectedFile(null);
      setSelectedFileName('');
      setFileDuration(null);
      setViewingResult(false);
      setTranscript('');
      setTranscriptSegments([]);
      setHistory([]);
      setSegmentDiagnostics(null);
      setLiveInterimText('');
      setSwStatus('unsupported');
      setSwMessage('Усі локальні кеші та Service Worker видалено. Оновіть сторінку з мережею, щоб знову ввімкнути офлайн-режим.');
      await refreshStorageSummary();
      setActivity('idle');
      const opfsPart = result.deletedOpfsEntries > 0 ? `, OPFS: ${result.deletedOpfsEntries}` : '';
      setMicNotice(
        `Сховище повністю очищено (кешів: ${result.deletedCaches.length}, файлів: ${result.deletedEntries}${opfsPart}, Service Worker: ${result.unregisteredWorkers}).`,
      );
    } catch (error) {
      setActivity('error');
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося виконати повне очищення сховища.');
    }
  }

  async function handleRecToggle() {
    if (isRecording) {
      const handle = recCaptureRef.current;
      recCaptureRef.current = null;
      setMicLevel(0);
      if (!handle) {
        setActivity('idle');
        return;
      }

      const result = await handle.stop();
      if (result.samples.length === 0) {
        setActivity('idle');
        setMicNotice('Запис порожній — мікрофон не зафіксував звук.');
        return;
      }

      lastRecordedSamplesRef.current = result.samples;
      lastRecordedDurationRef.current = result.durationSeconds;
      lastActionRef.current = 'rec';
      void dispatchSamplesToWorker(result.samples, { mode: 'rec' });
      return;
    }

    if (!appConfig || isBusy || !modelCapabilities.supportsLive) return;
    lastActionRef.current = 'rec';
    lastFileRef.current = null;
    lastRecordedSamplesRef.current = null;
    setSelectedFile(null);
    setSelectedFileName('');
    setResultSourceName('');
    resultSourceNameRef.current = '';
    setFileDuration(null);
    setViewingResult(false);
    setErrorMessage('');
    setMicNotice('');
    setCanRetry(false);
    setTranscript('');
    setTranscriptSegments([]);
    setSegmentDiagnostics(null);
    setLiveInterimText('');
    setMicSeconds(0);
    setMicLevel(0);

    try {
      const handle = await startRecCapture({
        sampleRate: appConfig.audioSampleRate,
        maxRecordingSeconds: micConfig.maxRecordingSeconds,
        onLevel: setMicLevel,
        onTick: setMicSeconds,
        onInterrupted: ({ samples, reason }) => {
          recCaptureRef.current = null;
          setMicLevel(0);
          setMicNotice(reason);
          if (samples.length === 0) {
            setActivity('idle');
            return;
          }
          lastRecordedSamplesRef.current = samples;
          void dispatchSamplesToWorker(samples, { mode: 'rec' });
        },
      });
      recCaptureRef.current = handle;
      setActivity('recording');
    } catch (error) {
      recCaptureRef.current = null;
      setActivity('error');
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося отримати доступ до мікрофона.');
      setErrorVariant((count) => count + 1);
      setCanRetry(true);
    }
  }

  async function finishLiveSession(notice?: string) {
    const session = liveSessionRef.current;
    liveSessionRef.current = null;
    setLiveStopping(true);
    setLiveSpeaking(false);
    setMicLevel(0);
    if (notice) setMicNotice(notice);

    if (session) {
      await session.stop();
    }

    setLiveModelPreparing(false);
    setLiveModelProgress(null);
    setLiveInterimText('');
    setLiveQueueCount(0);
    setLiveStopping(false);
    setLiveConnectionState('idle');
    const liveFinalText = liveTranscriptAccumRef.current.trim();
    const hasLiveText = Boolean(liveFinalText);
    const liveModelId = activeLiveEngineRef.current === 'system' ? 'system-speech' : selectedModelIdRef.current;
    setViewingResult(hasLiveText);
    if (hasLiveText) {
      setResultModelId(liveModelId);
      setResultSourceName('Голосовий запис');
      resultSourceNameRef.current = 'Голосовий запис';
      const nextHistory = addTranscriptHistoryItem({
        sourceName: 'Голосовий запис',
        modelId: liveModelId,
        text: liveFinalText,
        segments: liveSegmentsAccumRef.current,
      });
      activeHistoryIdRef.current = nextHistory[0]?.id ?? null;
      setHistory(nextHistory);
    }
    setActivity((current) => (current === 'error' ? current : 'idle'));
    if (!hasLiveText && !notice) {
      setMicNotice('Мовлення не розпізнано — спробуйте ще раз.');
    }
  }

  async function startSystemLiveSession(sessionId: number, resolvedLang: string) {
    setActiveLiveEngine('system');
    activeLiveEngineRef.current = 'system';
    setLiveModelPreparing(false);
    setLiveModelProgress(null);
    setLiveConnectionState('connecting');

    try {
      const session = await startSystemSpeechSession({
        lang: resolvedLang,
        languageId: selectedLanguageRef.current,
        appleOnly: true,
        onStateChange: (nextState) => {
          if (liveSessionIdRef.current === sessionId) {
            setLiveConnectionState(nextState === 'stopped' ? 'idle' : nextState);
          }
        },
        onSpeechState: (speaking) => {
          if (liveSessionIdRef.current === sessionId) setLiveSpeaking(speaking);
        },
        onTick: (seconds) => {
          if (liveSessionIdRef.current === sessionId) setMicSeconds(seconds);
        },
        onInterimChange: (text) => {
          if (liveSessionIdRef.current === sessionId) setLiveInterimText(text);
        },
        onFinalResult: (result) => {
          if (liveSessionIdRef.current !== sessionId || !result.text) return;
          liveTranscriptAccumRef.current = liveTranscriptAccumRef.current
            ? `${liveTranscriptAccumRef.current}\n${result.text}`
            : result.text;
          setTranscript(liveTranscriptAccumRef.current);
          setResultModelId('system-speech');
          const nextSeg: TranscriptSegment = {
            start: result.startSeconds,
            end: result.endSeconds,
            text: result.text,
            language: result.language,
          };
          liveSegmentsAccumRef.current = [...liveSegmentsAccumRef.current, nextSeg];
          setTranscriptSegments(liveSegmentsAccumRef.current);
        },
        onFatalError: (error) => {
          if (liveSessionIdRef.current !== sessionId) return;
          liveSessionRef.current = null;
          setLiveStopping(false);
          setLiveSpeaking(false);
          setLiveInterimText('');
          setLiveConnectionState('idle');
          const capturedText = liveTranscriptAccumRef.current.trim();
          if (capturedText) {
            setResultModelId('system-speech');
            setResultSourceName('Голосовий запис');
            resultSourceNameRef.current = 'Голосовий запис';
            const nextHistory = addTranscriptHistoryItem({
              sourceName: 'Голосовий запис',
              modelId: 'system-speech',
              text: capturedText,
              segments: liveSegmentsAccumRef.current,
            });
            activeHistoryIdRef.current = nextHistory[0]?.id ?? null;
            setHistory(nextHistory);
          }
          setActivity('error');
          setErrorMessage(error.message || 'Системне розпізнавання завершилося з помилкою.');
          setErrorAction(error.suggestWhisper ? 'switch-to-whisper' : null);
          setErrorVariant((count) => count + 1);
          setCanRetry(true);
        },
        onAutoStopped: (reason) => {
          if (liveSessionIdRef.current !== sessionId) return;
          liveSessionRef.current = null;
          setLiveStopping(false);
          setLiveSpeaking(false);
          setLiveInterimText('');
          setLiveConnectionState('idle');
          if (reason) setMicNotice(reason);
          const autoLiveText = liveTranscriptAccumRef.current.trim();
          setViewingResult(Boolean(autoLiveText));
          if (autoLiveText) {
            setResultModelId('system-speech');
            setResultSourceName('Голосовий запис');
            resultSourceNameRef.current = 'Голосовий запис';
            const nextHistory = addTranscriptHistoryItem({
              sourceName: 'Голосовий запис',
              modelId: 'system-speech',
              text: autoLiveText,
              segments: liveSegmentsAccumRef.current,
            });
            activeHistoryIdRef.current = nextHistory[0]?.id ?? null;
            setHistory(nextHistory);
          }
          setActivity((current) => (current === 'error' ? current : 'idle'));
        },
      });

      if (liveSessionIdRef.current !== sessionId) {
        await session.abort();
        return;
      }

      liveSessionRef.current = session;
      setActivity('live');
    } catch (error) {
      liveSessionRef.current = null;
      setLiveConnectionState('idle');
      setActivity('error');
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося запустити системне розпізнавання.');
      setErrorAction('switch-to-whisper');
      setErrorVariant((count) => count + 1);
      setCanRetry(true);
    }
  }

  async function startLiveWithOptions(skipPrivacyCheck = false) {
    if (isLive) {
      if (liveStopping) return;
      await finishLiveSession();
      return;
    }

    if (!appConfig || isBusy || !modelCapabilities.supportsLive) return;
    lastActionRef.current = 'live';
    lastFileRef.current = null;
    lastRecordedSamplesRef.current = null;

    if (liveEngineRef.current === 'system') {
      if (!systemSpeechSupport.supported) {
        setErrorMessage(
          systemSpeechSupport.reason === 'unsupported-platform'
            ? 'Системне розпізнавання доступне лише на пристроях Apple. Перейдіть на локальний Whisper.'
            : 'Системне розпізнавання недоступне у цьому браузері. Відкрийте сайт у Safari або перейдіть на локальний Whisper.',
        );
        setErrorAction('switch-to-whisper');
        setCanRetry(false);
        setActivity('error');
        return;
      }

      const resolvedLang = resolveSpeechRecognitionLang(selectedLanguageRef.current);
      if (!resolvedLang) {
        setErrorMessage(
          'Системне розпізнавання не підтримує автоматичне визначення мови. Оберіть конкретну мову або перейдіть на Whisper.',
        );
        setErrorAction('pick-language');
        setCanRetry(false);
        setActivity('error');
        return;
      }

      if (!skipPrivacyCheck && !systemSpeechNoticeAcceptedRef.current) {
        setErrorMessage('');
        setErrorAction(null);
        setSystemSpeechPrivacyPromptOpen(true);
        return;
      }

      const sessionId = ++liveSessionIdRef.current;
      liveTranscriptAccumRef.current = '';
      liveSegmentsAccumRef.current = [];
      setSelectedFile(null);
      setSelectedFileName('');
      setResultSourceName('');
      resultSourceNameRef.current = '';
      setFileDuration(null);
      setViewingResult(false);
      setErrorMessage('');
      setErrorAction(null);
      setMicNotice('');
      setCanRetry(false);
      setTranscript('');
      setTranscriptSegments([]);
      setSegmentDiagnostics(null);
      setLiveInterimText('');
      setMicSeconds(0);
      setMicLevel(0);
      setLiveSpeaking(false);
      setLiveQueueCount(0);
      setLiveStopping(false);

      await startSystemLiveSession(sessionId, resolvedLang);
      return;
    }

    if (!selectedModel || !workerRef.current) return;
    if (!ensureNetworkIfNeeded()) return;

    const sessionId = ++liveSessionIdRef.current;
    setActiveLiveEngine('whisper');
    activeLiveEngineRef.current = 'whisper';
    setLiveConnectionState('listening');
    liveTranscriptAccumRef.current = '';
    liveSegmentsAccumRef.current = [];
    setSelectedFile(null);
    setSelectedFileName('');
    setResultSourceName('');
    resultSourceNameRef.current = '';
    setFileDuration(null);
    setViewingResult(false);
    setErrorMessage('');
    setErrorAction(null);
    setMicNotice('');
    setCanRetry(false);
    setTranscript('');
    setTranscriptSegments([]);
    setSegmentDiagnostics(null);
    setLiveInterimText('');
    setMicSeconds(0);
    setMicLevel(0);
    setLiveSpeaking(false);
    setLiveQueueCount(0);
    setLiveStopping(false);
    setLiveModelPreparing(!modelReadyRef.current);
    setLiveModelProgress(null);

    try {
      const session = await startOrchestratedLiveSession({
        sampleRate: appConfig.audioSampleRate,
        startCapture: (captureCallbacks) =>
          startLiveCapture({
            sampleRate: appConfig.audioSampleRate,
            config: micConfig,
            vadPreference: liveVadPreference,
            defaultLiveVadEngine: deviceProfile?.defaultLiveVadEngine ?? 'silero',
            isInterimEnabled: captureCallbacks.isInterimEnabled,
            onSpeechState: (speaking) => {
              if (liveSessionIdRef.current === sessionId) setLiveSpeaking(speaking);
            },
            onLevel: (level) => {
              if (liveSessionIdRef.current === sessionId) setMicLevel(level);
            },
            onTick: (seconds) => {
              if (liveSessionIdRef.current === sessionId) setMicSeconds(seconds);
            },
            onUtteranceFinal: captureCallbacks.onUtteranceFinal,
            onUtteranceInterim: captureCallbacks.onUtteranceInterim,
            onUtteranceDiscard: captureCallbacks.onUtteranceDiscard,
            onVadFallback: captureCallbacks.onVadFallback,
            onInterrupted: captureCallbacks.onInterrupted,
          }),
        ensureModelLoaded: () => ensureModelLoadedInWorker({ keepActivity: true }),
        transcribeSegment: (task) => {
          const worker = workerRef.current;
          const config = appConfigRef.current;
          const model = catalogRef.current?.models.find((item) => item.id === selectedModelIdRef.current);
          if (!worker || !config || !model) {
            return Promise.reject(new Error('Фоновий потік розпізнавання недоступний.'));
          }
          const segmentId = ++liveSegmentSequenceRef.current;
          const audioCopy = task.audio.slice();
          return new Promise<LiveSegmentOutput>((resolve, reject) => {
            pendingLiveRequestsRef.current.set(segmentId, { resolve, reject });
            const request: WorkerRequest = {
              type: 'transcribe-live-segment',
              segmentId,
              utteranceId: task.utteranceId,
              isInterim: Boolean(task.isInterim),
              startSeconds: task.startSeconds,
              endSeconds: task.endSeconds,
              modelId: model.id,
              repository: model.repository,
              wasmDtype: model.wasmDtype,
              webgpuDtype: model.webgpuDtype,
              webgpuFp16Dtype: model.webgpuFp16Dtype,
              devicePreference: devicePreferenceRef.current === 'mwex-gpu' ? 'auto' : devicePreferenceRef.current,
              samples: audioCopy,
              sampleRate: config.audioSampleRate,
              language: resolvePipelineLanguage(selectedLanguageRef.current),
              chunkLengthSeconds: config.chunkDurationSeconds,
              strideLengthSeconds: config.chunkStrideSeconds,
              numBeams: task.isInterim ? 1 : resolveNumBeams(decodingQualityRef.current),
              debugLogging: config.debugLogging,
            };
            worker.postMessage(request, [audioCopy.buffer]);
          });
        },
        onModelStateChange: (modelState) => {
          if (liveSessionIdRef.current !== sessionId) return;
          setLiveModelPreparing(modelState === 'preparing');
          if (modelState !== 'preparing') {
            setLiveModelProgress(null);
          }
        },
        onDeviceChange: (device) => {
          if (liveSessionIdRef.current === sessionId) setInferenceDevice(device);
        },
        onInterimChange: (text) => {
          if (liveSessionIdRef.current === sessionId) setLiveInterimText(text);
        },
        onFinalResult: (result) => {
          if (liveSessionIdRef.current !== sessionId) return;
          if (!result.text) return;
          liveTranscriptAccumRef.current = liveTranscriptAccumRef.current
            ? `${liveTranscriptAccumRef.current}\n${result.text}`
            : result.text;
          setTranscript(liveTranscriptAccumRef.current);
          setResultModelId(selectedModelIdRef.current);
          const nextSeg: TranscriptSegment = {
            start: result.startSeconds,
            end: result.endSeconds,
            text: result.text,
            language: result.language,
          };
          liveSegmentsAccumRef.current = [...liveSegmentsAccumRef.current, nextSeg];
          setTranscriptSegments(liveSegmentsAccumRef.current);
        },
        onQueueChange: (state) => {
          if (liveSessionIdRef.current === sessionId) {
            setLiveQueueCount(state.pendingFinalCount);
          }
        },
        onVadFallback: () => {
          if (liveSessionIdRef.current === sessionId) {
            setActiveLiveVadEngine('energy');
          }
        },
        onBufferLimitReached: (reason) => {
          if (liveSessionIdRef.current === sessionId) {
            setMicNotice(reason);
          }
        },
        onSegmentError: (error) => {
          if (liveSessionIdRef.current === sessionId) {
            setErrorMessage(error instanceof Error ? error.message : 'Помилка під час розпізнавання фрагмента.');
          }
        },
        onFatalError: (error) => {
          if (liveSessionIdRef.current !== sessionId) return;
          liveSessionRef.current = null;
          setLiveModelPreparing(false);
          setLiveModelProgress(null);
          setLiveStopping(false);
          setLiveSpeaking(false);
          setLiveQueueCount(0);
          setLiveInterimText('');
          setMicLevel(0);
          setActivity('error');
          setErrorMessage(error.message || 'Не вдалося підготувати розпізнавання.');
          setErrorVariant((count) => count + 1);
          setCanRetry(true);
        },
        onAutoStopped: (reason) => {
          if (liveSessionIdRef.current !== sessionId) return;
          liveSessionRef.current = null;
          setLiveModelPreparing(false);
          setLiveModelProgress(null);
          setLiveStopping(false);
          setLiveSpeaking(false);
          setLiveQueueCount(0);
          setLiveInterimText('');
          setMicLevel(0);
          if (reason) setMicNotice(reason);
          const autoLiveText = liveTranscriptAccumRef.current.trim();
          setViewingResult(Boolean(autoLiveText));
          if (autoLiveText) {
            setResultSourceName('Голосовий запис');
            resultSourceNameRef.current = 'Голосовий запис';
            const nextHistory = addTranscriptHistoryItem({
              sourceName: 'Голосовий запис',
              modelId: selectedModelIdRef.current,
              text: autoLiveText,
              segments: liveSegmentsAccumRef.current,
            });
            activeHistoryIdRef.current = nextHistory[0]?.id ?? null;
            setHistory(nextHistory);
          }
          setActivity((current) => (current === 'error' ? current : 'idle'));
        },
      });

      if (liveSessionIdRef.current !== sessionId) {
        await session.abort();
        return;
      }

      liveSessionRef.current = session;
      setActiveLiveVadEngine(session.activeVadEngine);
      setActivity('live');
    } catch (error) {
      liveSessionRef.current = null;
      setLiveModelPreparing(false);
      setLiveModelProgress(null);
      setLiveConnectionState('idle');
      setActivity('error');
      setErrorMessage(error instanceof Error ? error.message : 'Не вдалося отримати доступ до мікрофона.');
      setErrorAction(null);
      setErrorVariant((count) => count + 1);
      setCanRetry(true);
    }
  }

  async function handleLiveToggle() {
    await startLiveWithOptions(false);
  }

  async function acceptSystemSpeechNoticeAndStart() {
    setSystemSpeechNoticeAccepted(true);
    systemSpeechNoticeAcceptedRef.current = true;
    saveUserPreferences({ systemSpeechNoticeAccepted: true });
    setSystemSpeechPrivacyPromptOpen(false);
    await startLiveWithOptions(true);
  }

  function dismissSystemSpeechPrivacyPrompt(switchToWhisper = false) {
    setSystemSpeechPrivacyPromptOpen(false);
    if (switchToWhisper) {
      setLiveEngine('whisper');
      liveEngineRef.current = 'whisper';
      saveUserPreferences({ liveEngine: 'whisper' });
      setErrorMessage('');
      setErrorAction(null);
      if (activity === 'error') setActivity('idle');
    }
  }

  async function retryLastAction() {
    const action = lastActionRef.current;
    setErrorMessage('');
    setErrorAction(null);
    setCanRetry(false);
    setActivity('idle');

    if (action === 'file' && lastFileRef.current) {
      await processAudioFile(lastFileRef.current);
      return;
    }
    if (action === 'rec') {
      if (lastRecordedSamplesRef.current) {
        void dispatchSamplesToWorker(lastRecordedSamplesRef.current, { mode: 'rec' });
      } else {
        await handleRecToggle();
      }
      return;
    }
    if (action === 'live') {
      await handleLiveToggle();
    }
  }

  async function handleCopyTranscript(format: TranscriptExportFormat = 'txt') {
    const content = buildTranscriptExport(format, transcriptSegments, transcript, {
      sourceName: resultSourceName,
    });
    const result = await copyTextWithFallback(content || transcript);
    if (result.ok) {
      return;
    }
    const outputEl = document.getElementById('transcript-output') as HTMLTextAreaElement | null;
    if (outputEl) {
      outputEl.focus();
      outputEl.select();
    }
    setMicNotice('Текст виділено — натисніть «Копіювати» (Ctrl+C / ⌘C) у браузері.');
  }

  function handleDownloadTranscript(format: TranscriptExportFormat) {
    const content = buildTranscriptExport(format, transcriptSegments, transcript, {
      sourceName: resultSourceName,
    });
    if (!content) return;
    const { filename, mimeType } = buildExportFileMeta(resultSourceName, format);
    if (triggerTextDownload(content, filename, mimeType)) {
      setMicNotice(`Збережено файл ${filename}`);
    }
  }

  function saveEditedTranscript(updates: { text: string; segments?: TranscriptSegment[] }) {
    const cleanText = updates.text.trim();
    if (!cleanText) return;
    const nextSegments = updates.segments !== undefined ? updates.segments : [];
    setTranscript(cleanText);
    setTranscriptSegments(nextSegments);
    if (activeHistoryIdRef.current) {
      setHistory(
        updateTranscriptHistoryItem(activeHistoryIdRef.current, {
          text: cleanText,
          segments: nextSegments,
        }),
      );
    }
    setMicNotice('Зміни збережено.');
  }

  function renameResultSource(nextName: string) {
    const cleanName = nextName.trim();
    if (!cleanName) return;
    setResultSourceName(cleanName);
    resultSourceNameRef.current = cleanName;
    if (activeHistoryIdRef.current) {
      setHistory(updateTranscriptHistoryItem(activeHistoryIdRef.current, { sourceName: cleanName }));
    }
  }

  function openHistoryItem(id: string) {
    const item = history.find((entry) => entry.id === id);
    if (!item) return;
    activeHistoryIdRef.current = item.id;
    setSelectedFile(null);
    setSelectedFileName('');
    setFileDuration(null);
    setResultSourceName(item.sourceName);
    resultSourceNameRef.current = item.sourceName;
    setResultModelId(item.modelId);
    setTranscript(item.text);
    setTranscriptSegments(item.segments);
    setViewingResult(true);
    setErrorMessage('');
    setMicNotice('');
    if (activity === 'error') {
      setActivity('idle');
    }
  }

  function deleteHistoryItem(id: string) {
    setHistory(deleteTranscriptHistoryItem(id));
  }

  function clearHistory() {
    setHistory(clearTranscriptHistory());
  }

  function refreshFlightLog() {
    setFlightLogNotice('');
    syncFlightLogView();
  }

  async function copyFlightLog() {
    const text = formatFlightLogText(readFlightRecorderSnapshot());
    setFlightLogText(text);
    const result = await copyTextWithFallback(text);
    setFlightLogNotice(result.ok ? 'Лог скопійовано.' : 'Не вдалося скопіювати лог.');
  }

  async function sendFlightLogToServer() {
    if (flightLogSending) return;
    const text = formatFlightLogText(readFlightRecorderSnapshot());
    setFlightLogText(text);
    setFlightLogSending(true);
    setFlightLogNotice('');
    try {
      const response = await fetch('/api/debug-logs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          logText: text,
          platform: deviceProfileRef.current?.platform ?? 'unknown',
          deviceSummary: deviceProfileRef.current?.summaryLabel ?? '',
          userAgent: typeof navigator !== 'undefined' ? navigator.userAgent : '',
        }),
      });
      const body = (await response.json().catch(() => ({}))) as {
        ok?: boolean;
        filename?: string;
        error?: string;
      };
      if (!response.ok || !body.ok) {
        throw new Error(body.error || `Помилка сервера (${response.status}).`);
      }
      setFlightLogNotice(`Відправлено: ${body.filename ?? 'OK'}`);
    } catch (error) {
      setFlightLogNotice(
        error instanceof Error ? error.message : 'Не вдалося відправити логи на сервер.',
      );
    } finally {
      setFlightLogSending(false);
    }
  }

  function clearFlightLog() {
    clearFlightRecorder();
    setFlightLogNotice('Журнал очищено.');
    syncFlightLogView();
  }

  const selectedModelRisky = isModelRiskyForProfile(selectedModel, deviceProfile);
  const selectedModelCached = Boolean(selectedModel && modelCacheStatus?.cachedModelIds.includes(selectedModel.id));
  const selectedModelOfflineReady = Boolean(
    selectedModel && modelCacheStatus?.offlineReadyModelIds.includes(selectedModel.id),
  );
  selectedModelCachedRef.current = selectedModelCached;

  const isOfflineReady = computeOfflineReadiness({
    swStatus,
    shellAssetsReady: modelCacheStatus?.shellAssetsReady ?? false,
    selectedModelOfflineReady,
  });
  isOfflineReadyRef.current = isOfflineReady;

  const modelAvailability = getModelAvailabilityState({
    modelReady,
    selectedModelCached,
    cacheAccessible: modelCacheStatus?.accessible ?? true,
    inferenceDevice,
  });
  const showCertGuide = Boolean(
    caCertAvailable && (swStatus === 'ssl-blocked' || swStatus === 'unsupported' || modelCacheStatus?.accessible === false),
  );
  const settingsNeedsAttention = shouldHighlightSettings({
    cacheAccessible: modelCacheStatus?.accessible ?? true,
    showCertGuide,
  });
  const cachedModelLabels = (catalog?.models ?? [])
    .filter((model) => modelCacheStatus?.cachedModelIds.includes(model.id))
    .map((model) => model.label.split(' · ')[0]);
  const webgpuOptionAvailable = deviceProfile ? deviceProfile.availableDevicePreferences.includes('webgpu') : true;
  const activeHybridGpuSplit = isHybridGpuSplitProfile(
    resolveSplitModelProfile(selectedModel, {
      platform: deviceProfile?.platform ?? 'desktop',
      devicePreference,
      webgpuAvailable: webgpuOptionAvailable,
    }),
  );
  const autoDeviceLabel = deviceProfile?.platform === 'ios'
    ? activeHybridGpuSplit
      ? 'Авто (GPU)'
      : 'Авто (CPU для iOS)'
    : webgpuOptionAvailable
      ? 'Авто (GPU)'
      : 'Авто (CPU)';
  const autoLiveVadLabel = deviceProfile?.defaultLiveVadEngine === 'energy'
    ? 'Авто (економний)'
    : 'Авто (точний)';
  const selectedLanguageLabel =
    catalog?.languages.find((language) => language.id === selectedLanguage)?.label ?? 'Авто';
  const activePlatform = deviceProfile?.platform ?? 'desktop';
  const activeModelId = liveEngine === 'system' ? APPLE_SYSTEM_MODEL_ID : selectedModelId;
  const modelCapabilities = resolveModelCapabilities({
    model: liveEngine === 'system' ? null : selectedModel,
    modelId: activeModelId,
    platform: activePlatform,
    webgpuAvailable: webgpuOptionAvailable,
    systemSpeechSupported: systemSpeechSupport.supported,
    devicePreference,
  });
  const availableLanguages = filterLanguagesForModel(catalog?.languages ?? [], modelCapabilities);
  const activeWgpuProfile = modelCapabilities.isMwexActive;
  const configStatusParts = activeWgpuProfile
    ? {
        modelEngine: `${(selectedModel?.label || 'Large-v3 Turbo').split(' · ')[0].trim()} · ${MWEX_ENGINE_NAME} (GPU)`,
        languageLine: `Мова: ${/^автоматично$/i.test(selectedLanguageLabel.split(' (')[0].trim()) ? 'Авто' : selectedLanguageLabel.split(' (')[0].trim()}`,
      }
    : formatConfigStatusParts({
        modelLabel: liveEngine === 'system' ? APPLE_SYSTEM_MODEL_LABEL : selectedModel?.label,
        languageLabel: selectedLanguageLabel,
        devicePreference: devicePreference === 'mwex-gpu' ? 'auto' : devicePreference,
        inferenceDevice,
        platform: activePlatform,
        webgpuAvailable: webgpuOptionAvailable,
        hybridGpuSplitActive: activeHybridGpuSplit,
        liveEngine,
        systemSpeechAvailable: systemSpeechSupport.supported,
      });
  const compactConfigSummary = `${configStatusParts.modelEngine} · ${configStatusParts.languageLine}`;

  const stage = resolveWorkspaceStage({
    activity,
    hasTranscript: Boolean(transcript || liveInterimText),
    viewingResult,
  });
  const hasSavedResult = Boolean(transcript && !viewingResult);
  const progressDisplay = formatProgressDisplay({
    activity,
    progress,
    progressSource,
    modelName: selectedModel?.label,
    workerStatus,
    windowed: isWindowedRun,
  });
  const windowedRemainingSeconds = isWindowedRun
    ? estimateActiveWindowRemainingSeconds({
        samples: windowedTimingSamples,
        completedAudioSeconds: windowedCompletedAudioSeconds,
        totalAudioSeconds: windowedTotalAudioSeconds,
      })
    : null;
  const measuredRemainingHint = formatRemainingMinutesHint(windowedRemainingSeconds);
  const waitHint =
    measuredRemainingHint ||
    estimateWaitHint({
      durationSeconds: fileDuration ?? lastRecordedDurationRef.current,
      platform: deviceProfile?.platform ?? 'desktop',
      devicePreference,
      webgpuAvailable: webgpuOptionAvailable,
      modelId: selectedModelId,
    });
  const catScene = resolveCatScene({
    phase: progressDisplay.phase,
    percent: progressDisplay.percent,
    elapsedSeconds: processingElapsedSeconds,
    effectiveWaitSeconds: catBoredomSeconds,
    durationSeconds: fileDuration ?? lastRecordedDurationRef.current,
    remainingSeconds: windowedRemainingSeconds,
    hasError: Boolean(errorMessage),
    errorVariant,
    sessionSeed: catSessionSeed,
  });

  return {
    state: {
      appName: appConfig?.appName ?? 'BoScriber',
      appReady: Boolean(appConfig && catalog),
      stage,
      activity,
      isOnline,
      isOfflineReady,
      isRecording,
      isLive,
      isProcessing,
      isBusy,
      catalog,
      deviceProfile,
      selectedModelId,
      selectedModel,
      selectedModelRisky,
      selectedModelCached,
      modelReady,
      modelAvailability,
      inferenceDevice,
      devicePreference,
      webgpuOptionAvailable,
      autoDeviceLabel,
      liveVadPreference,
      autoLiveVadLabel,
      activeLiveVadEngine,
      liveEngine,
      activeLiveEngine,
      liveConnectionState,
      showSystemLiveOption: systemSpeechSupport.appleDevice,
      systemSpeechSupport,
      systemSpeechPrivacyPromptOpen,
      systemSpeechPrivacyNotice: SYSTEM_SPEECH_PRIVACY_NOTICE,
      selectedLanguage,
      selectedLanguageLabel,
      decodingQuality,
      configStatusParts,
      compactConfigSummary,
      selectedFile,
      selectedFileKind,
      selectedFileName,
      isExtractingVideoAudio,
      videoExtractProgress,
      canStartSelectedFile: Boolean(
        selectedFile &&
          !isBusy &&
          !isExtractingVideoAudio &&
          (selectedFileKind === 'audio' || videoReadyToStart),
      ),
      resultSourceName,
      fileDuration,
      filePreviewUrl,
      hasSavedResult,
      audioFileAccept: MEDIA_FILE_ACCEPT,
      progressDisplay,
      waitHint,
      catScene,
      liveModelPreparing,
      liveModelProgress,
      micSeconds,
      micLevel,
      micNotice,
      liveSpeaking,
      liveQueueCount,
      liveStopping,
      liveInterimText,
      partialPreviewText: extractPartialPreviewSnippet(transcript),
      transcript,
      transcriptSegments,
      history,
      showQualityUpgradeHint: isLowAccuracyModel(resultModelId || selectedModelId),
      segmentDiagnostics,
      errorMessage,
      errorAction,
      canRetry,
      swStatus,
      swMessage,
      storageSummary,
      modelCacheStatus,
      cachedModelLabels,
      showCertGuide,
      settingsNeedsAttention,
      confirmFullReset,
      flightLogText,
      flightLogCrashDetected,
      flightLogSending,
      flightLogNotice,
      activeModelId,
      modelCapabilities,
      availableLanguages,
    },
    actions: {
      selectModel: (modelId: string) => {
        if (isAppleSystemModelId(modelId)) {
          if (!systemSpeechSupport.appleDevice) return;
          setLiveEngine('system');
          liveEngineRef.current = 'system';
          saveUserPreferences({ liveEngine: 'system' });
          if (selectedLanguageRef.current === 'auto') {
            setSelectedLanguage('uk');
            saveUserPreferences({ languageId: 'uk' });
          }
          setSelectedFile(null);
          setSelectedFileKind(null);
          setFileDuration(null);
          setErrorMessage('');
          setErrorAction(null);
          setCanRetry(false);
          if (activity === 'error') setActivity('idle');
          return;
        }
        setLiveEngine('whisper');
        liveEngineRef.current = 'whisper';
        setSelectedModelId(modelId);
        saveUserPreferences({ modelId, liveEngine: 'whisper' });
        setModelReady(false);
        setProgress(null);
        setProgressSource(null);
        setErrorMessage('');
        setErrorAction(null);
        setCanRetry(false);
        if (activity === 'error') setActivity('idle');
      },
      selectDevicePreference: (preference: DevicePreference) => {
        const switchedFromCpuFallback = errorAction === 'switch-to-cpu' && preference === 'wasm';
        setDevicePreference(preference);
        devicePreferenceRef.current = preference;
        saveUserPreferences({ devicePreference: preference });
        setModelReady(false);
        setInferenceDevice(null);
        setProgress(null);
        setProgressSource(null);
        setErrorMessage('');
        setErrorAction(null);
        setCanRetry(false);
        if (activity === 'error') {
          setActivity('idle');
        }
        if (switchedFromCpuFallback) {
          setMicNotice('Перемкнуто на режим CPU — повільніший, але стабільніший.');
        }
        void refreshStorageSummary(preference);
      },
      selectLiveVadPreference: (preference: LiveVadPreference) => {
        setLiveVadPreference(preference);
        saveUserPreferences({ liveVadPreference: preference });
      },
      selectLiveEngine: (engine: LiveEnginePreference) => {
        const nextEngine: LiveEnginePreference =
          engine === 'system' && systemSpeechSupport.appleDevice ? 'system' : 'whisper';
        setLiveEngine(nextEngine);
        liveEngineRef.current = nextEngine;
        saveUserPreferences({ liveEngine: nextEngine });
        setErrorMessage('');
        setErrorAction(null);
        setCanRetry(false);
        if (activity === 'error') {
          setActivity('idle');
        }
      },
      acceptSystemSpeechNoticeAndStart,
      dismissSystemSpeechPrivacyPrompt,
      selectLanguage: (languageId: string) => {
        setSelectedLanguage(languageId);
        saveUserPreferences({ languageId });
        if (errorAction === 'pick-language' && languageId !== 'auto') {
          setErrorMessage('');
          setErrorAction(null);
          if (activity === 'error') setActivity('idle');
        }
      },
      selectDecodingQuality: (quality: DecodingQuality) => {
        setDecodingQuality(quality);
        saveUserPreferences({ decodingQuality: quality });
      },
      handleLoadModel,
      handleFileChange,
      handleStartFileTranscription,
      stopFileTranscription,
      clearSelectedFile,
      startNewSession,
      returnToResult,
      handleRecToggle,
      handleLiveToggle,
      retryLastAction,
      handleCopyTranscript,
      handleDownloadTranscript,
      saveEditedTranscript,
      renameResultSource,
      openHistoryItem,
      deleteHistoryItem,
      clearHistory,
      refreshStorageSummary,
      handleFullReset,
      cancelFullReset: () => setConfirmFullReset(false),
      dismissNotice: () => setMicNotice(''),
      refreshFlightLog,
      copyFlightLog,
      sendFlightLogToServer,
      clearFlightLog,
    },
  };
}
