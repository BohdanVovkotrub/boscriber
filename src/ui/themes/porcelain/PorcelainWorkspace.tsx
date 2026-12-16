import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import type { LiveVadPreference } from '../../../features/device/deviceProfile.js';
import { resolveAppPath } from '../../../features/offline/appPaths.js';
import {
  APPLE_SYSTEM_MODEL_ID,
  APPLE_SYSTEM_MODEL_LABEL,
  formatModelListOptionLabel,
} from '../../../features/models/modelCapabilities.js';
import type { AudioSegmentDiagnostic } from '../../../features/transcription/audioDiagnostics';
import type { DevicePreference } from '../../../features/transcription/inferenceDevice';
import {
  buildReadableParagraphs,
  formatShortTimestamp,
  formatTranscriptSrt,
  normalizeTranscriptSegments,
  type TranscriptExportFormat,
} from '../../../features/transcription/transcriptExport.js';
import { formatHistoryTimestamp } from '../../../features/transcription/transcriptHistory.js';
import { formatClock, type WhisperViewModel } from '../../../app/useWhisperController';
import {
  formatMediaDuration,
  resolveResultNavigation,
  type ResultOrigin,
} from '../../workspaceStage.js';
import { CatTheater } from './CatTheater';
import './porcelain.css';

interface PorcelainWorkspaceProps {
  vm: WhisperViewModel;
}

const IOS_DRAWER_DURATION_MS = 360;

/** Keeps a slide-over drawer or pushed view mounted until its iOS push/pop transition finishes. */
function useDrawerTransition(
  isOpen: boolean,
  durationMs = IOS_DRAWER_DURATION_MS,
  instantEnter = false,
) {
  const [mounted, setMounted] = useState(isOpen);
  const [visible, setVisible] = useState(isOpen);

  useEffect(() => {
    const reducedMotion =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (isOpen) {
      setMounted(true);
      if (reducedMotion || instantEnter) {
        setVisible(true);
        return;
      }
      let innerRaf = 0;
      const outerRaf = window.requestAnimationFrame(() => {
        innerRaf = window.requestAnimationFrame(() => {
          setVisible(true);
        });
      });
      return () => {
        window.cancelAnimationFrame(outerRaf);
        if (innerRaf) window.cancelAnimationFrame(innerRaf);
      };
    }

    setVisible(false);
    if (reducedMotion) {
      setMounted(false);
      return;
    }
    const timer = window.setTimeout(() => {
      setMounted(false);
    }, durationMs);
    return () => {
      window.clearTimeout(timer);
    };
  }, [isOpen, durationMs, instantEnter]);

  return { mounted, visible };
}

export function PorcelainWorkspace({ vm }: PorcelainWorkspaceProps) {
  const { state, actions } = vm;
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [confirmClearHistory, setConfirmClearHistory] = useState(false);
  const [resultFormat, setResultFormat] = useState<'txt' | 'timestamps' | 'srt'>('txt');
  const [downloadMenuOpen, setDownloadMenuOpen] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [isPreviewPlaying, setIsPreviewPlaying] = useState(false);
  const [partialExpanded, setPartialExpanded] = useState(false);
  const [holdWaitUnderlay, setHoldWaitUnderlay] = useState(false);
  const [resultInstantEnter, setResultInstantEnter] = useState(false);
  const [resultOrigin, setResultOrigin] = useState<ResultOrigin>('file');
  const [isLiveReversing, setIsLiveReversing] = useState(false);
  const [reverseFlipToken, setReverseFlipToken] = useState(0);
  const prevStageRef = useRef(state.stage);
  const partialExpandedRef = useRef(partialExpanded);
  partialExpandedRef.current = partialExpanded;
  const recordBtnRef = useRef<HTMLButtonElement | null>(null);
  const homeBtnRectRef = useRef<DOMRect | null>(null);
  const liveBtnRectRef = useRef<DOMRect | null>(null);
  const flipCleanupTimerRef = useRef<number | null>(null);
  const liveReverseTimerRef = useRef<number | null>(null);

  const isLiveStage = state.stage === 'live';
  const isResultStage = state.stage === 'result';
  const resultNav = resolveResultNavigation(resultOrigin);
  const isLiveResultMode = resultNav.exitMode === 'reverse-live';
  const instantEnterNow = isResultStage && (resultInstantEnter || partialExpanded);
  const settingsDrawer = useDrawerTransition(settingsOpen);
  const historyDrawer = useDrawerTransition(historyOpen);
  const resultDrawer = useDrawerTransition(
    isResultStage,
    isLiveResultMode ? 280 : IOS_DRAWER_DURATION_MS,
    instantEnterNow,
  );
  const anyOverlayPushingBase =
    settingsDrawer.visible ||
    historyDrawer.visible ||
    (resultDrawer.visible && !isLiveResultMode);
  const historyPushedByResult =
    historyDrawer.visible && resultDrawer.visible && resultOrigin === 'history';
  const [isEditingResult, setIsEditingResult] = useState(false);
  const [editDraftText, setEditDraftText] = useState('');
  const [editDraftSegments, setEditDraftSegments] = useState<Array<{ start: number; end: number; text: string; language?: string }>>([]);
  const [isEditingTitle, setIsEditingTitle] = useState(false);
  const [titleDraft, setTitleDraft] = useState('');
  const [copiedPulse, setCopiedPulse] = useState(false);
  const copiedTimerRef = useRef<number | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const previewMediaRef = useRef<HTMLMediaElement | null>(null);
  const downloadMenuRef = useRef<HTMLDivElement | null>(null);
  const rootRef = useRef<HTMLDivElement | null>(null);

  // Keep root height pixel-synced with the real visible viewport on iOS Safari (browser pill & keyboard)
  useEffect(() => {
    const el = rootRef.current;
    if (!el || typeof window === 'undefined') return;
    const syncViewportHeight = () => {
      const vv = window.visualViewport;
      const height = vv && vv.height > 0 ? Math.round(vv.height) : window.innerHeight;
      if (height > 0) {
        el.style.setProperty('--pw-app-height', `${height}px`);
      }
    };
    syncViewportHeight();
    window.addEventListener('resize', syncViewportHeight);
    window.addEventListener('orientationchange', syncViewportHeight);
    window.visualViewport?.addEventListener('resize', syncViewportHeight);
    return () => {
      window.removeEventListener('resize', syncViewportHeight);
      window.removeEventListener('orientationchange', syncViewportHeight);
      window.visualViewport?.removeEventListener('resize', syncViewportHeight);
    };
  }, []);

  useEffect(() => {
    if (!downloadMenuOpen) return;
    const onPointerDown = (event: MouseEvent) => {
      if (downloadMenuRef.current && !downloadMenuRef.current.contains(event.target as Node)) {
        setDownloadMenuOpen(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDownloadMenuOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [downloadMenuOpen]);

  useEffect(() => {
    setDownloadMenuOpen(false);
    setIsEditingResult(false);
    setIsEditingTitle(false);
    setCopiedPulse(false);
    const prevStage = prevStageRef.current;
    prevStageRef.current = state.stage;
    const cameFromWait = prevStage === 'transcribing' || prevStage === 'preparing';

    if (state.stage === 'live') {
      setResultOrigin('live');
      setIsLiveReversing(false);
    } else if (state.stage === 'transcribing' || state.stage === 'preparing') {
      setResultOrigin('file');
      setIsLiveReversing(false);
    } else if (state.stage === 'result' && prevStage === 'live') {
      setResultOrigin('live');
    } else if (state.stage === 'ready' && prevStage === 'live') {
      // Empty live recording stopped cleanly: reverse-morph back to Home
      setIsLiveReversing(true);
      setReverseFlipToken((n) => n + 1);
      if (liveReverseTimerRef.current !== null) window.clearTimeout(liveReverseTimerRef.current);
      liveReverseTimerRef.current = window.setTimeout(() => setIsLiveReversing(false), 450);
    }

    if (state.stage === 'result' && cameFromWait) {
      setResultOrigin('file');
      if (partialExpandedRef.current) {
        // Already viewing live transcript: morph cleanly into Result without a redundant second slide
        setResultInstantEnter(true);
        setHoldWaitUnderlay(false);
        const resetTimer = window.setTimeout(() => setResultInstantEnter(false), 60);
        setPartialExpanded(false);
        return () => window.clearTimeout(resetTimer);
      }
      // Keep the Cat stage briefly underneath while Result slides in right-to-left (zero flash to Home)
      setResultInstantEnter(false);
      setHoldWaitUnderlay(true);
      const holdTimer = window.setTimeout(() => setHoldWaitUnderlay(false), IOS_DRAWER_DURATION_MS + 40);
      return () => window.clearTimeout(holdTimer);
    }

    setResultInstantEnter(false);
    setHoldWaitUnderlay(false);
    if (state.stage !== 'transcribing' && state.stage !== 'preparing') {
      setPartialExpanded(false);
    }
  }, [state.stage]);

  // Shared-element FLIP flight for the circular Record/Stop button (Home <-> Live & Reverse-Live exit)
  useLayoutEffect(() => {
    const el = recordBtnRef.current;
    if (!el || typeof window === 'undefined') return;
    const reducedMotion =
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const currentRect = el.getBoundingClientRect();
    if (currentRect.width <= 0 || currentRect.height <= 0) return;

    const runFlip = (fromRect: DOMRect | null) => {
      if (!fromRect || reducedMotion || fromRect.width <= 0) return;
      const dx = (fromRect.left + fromRect.width / 2) - (currentRect.left + currentRect.width / 2);
      const dy = (fromRect.top + fromRect.height / 2) - (currentRect.top + currentRect.height / 2);
      const scale = fromRect.width / currentRect.width;
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1 && Math.abs(scale - 1) < 0.01) return;

      if (flipCleanupTimerRef.current !== null) {
        window.clearTimeout(flipCleanupTimerRef.current);
      }
      el.style.transition = 'none';
      el.style.transform = `translate3d(${dx}px, ${dy}px, 0) scale(${scale})`;
      // Force synchronous layout so the inverted frame commits before animating
      void el.getBoundingClientRect();
      el.style.transition = 'transform 420ms cubic-bezier(0.32, 0.72, 0, 1)';
      el.style.transform = 'translate3d(0, 0, 0) scale(1)';
      flipCleanupTimerRef.current = window.setTimeout(() => {
        el.style.transition = '';
        el.style.transform = '';
        flipCleanupTimerRef.current = null;
      }, 440);
    };

    if (isLiveStage) {
      liveBtnRectRef.current = currentRect;
      runFlip(homeBtnRectRef.current);
    } else if (reverseFlipToken > 0) {
      homeBtnRectRef.current = currentRect;
      runFlip(liveBtnRectRef.current);
    } else {
      homeBtnRectRef.current = currentRect;
    }
  }, [isLiveStage, reverseFlipToken]);

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
      if (flipCleanupTimerRef.current !== null) {
        window.clearTimeout(flipCleanupTimerRef.current);
      }
      if (liveReverseTimerRef.current !== null) {
        window.clearTimeout(liveReverseTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    setIsPreviewPlaying(false);
    if (previewMediaRef.current) {
      previewMediaRef.current.pause();
      previewMediaRef.current.currentTime = 0;
    }
  }, [state.filePreviewUrl, state.stage]);

  function stopPreviewPlayback() {
    if (previewMediaRef.current) {
      previewMediaRef.current.pause();
      previewMediaRef.current.currentTime = 0;
    }
    setIsPreviewPlaying(false);
  }

  async function togglePreviewPlayback() {
    const mediaEl = previewMediaRef.current;
    if (!mediaEl || !state.filePreviewUrl) return;
    if (isPreviewPlaying) {
      mediaEl.pause();
      setIsPreviewPlaying(false);
      return;
    }
    try {
      await mediaEl.play();
      setIsPreviewPlaying(true);
    } catch {
      setIsPreviewPlaying(false);
    }
  }

  useEffect(() => {
    if (!settingsOpen && !historyOpen && !state.systemSpeechPrivacyPromptOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      if (state.systemSpeechPrivacyPromptOpen) {
        actions.dismissSystemSpeechPrivacyPrompt(false);
      } else if (settingsOpen) {
        setSettingsOpen(false);
      } else if (historyOpen && !isResultStage) {
        setHistoryOpen(false);
        setConfirmClearHistory(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [settingsOpen, historyOpen, isResultStage, state.systemSpeechPrivacyPromptOpen, actions]);

  const readableParagraphs = buildReadableParagraphs(state.transcriptSegments, state.transcript);
  const normalizedCues = normalizeTranscriptSegments(state.transcriptSegments, state.transcript);
  const srtPreviewText = formatTranscriptSrt(state.transcriptSegments, state.transcript);
  const distinctLanguages = new Set(normalizedCues.map((cue) => cue.language).filter(Boolean));
  const showLanguageTags = distinctLanguages.size > 1;

  function triggerDownload(format: TranscriptExportFormat) {
    setDownloadMenuOpen(false);
    actions.handleDownloadTranscript(format);
  }

  async function triggerCopyWithFeedback() {
    await actions.handleCopyTranscript(resultFormat);
    setCopiedPulse(true);
    if (copiedTimerRef.current !== null) {
      window.clearTimeout(copiedTimerRef.current);
    }
    copiedTimerRef.current = window.setTimeout(() => {
      setCopiedPulse(false);
      copiedTimerRef.current = null;
    }, 1600);
  }

  function startEditingTitle() {
    setTitleDraft(state.resultSourceName || 'Голосовий запис');
    setIsEditingTitle(true);
  }

  function commitTitleEdit() {
    const clean = titleDraft.trim();
    if (clean && clean !== (state.resultSourceName || 'Голосовий запис')) {
      actions.renameResultSource(clean);
    }
    setIsEditingTitle(false);
  }

  function cancelTitleEdit() {
    setIsEditingTitle(false);
  }

  function startEditingResult() {
    if (resultFormat === 'srt') {
      setResultFormat('timestamps');
    }
    setEditDraftText(readableParagraphs.join('\n\n'));
    setEditDraftSegments(
      normalizedCues.map((cue) => ({
        start: cue.start,
        end: cue.end,
        text: cue.text,
        language: cue.language,
      })),
    );
    setDownloadMenuOpen(false);
    setIsEditingResult(true);
  }

  function cancelEditingResult() {
    setIsEditingResult(false);
  }

  function commitEditedResult() {
    if (resultFormat === 'timestamps') {
      const cleaned = editDraftSegments
        .map((seg) => ({ ...seg, text: seg.text.trim() }))
        .filter((seg) => seg.text.length > 0);
      if (cleaned.length > 0) {
        actions.saveEditedTranscript({
          text: cleaned.map((seg) => seg.text).join('\n'),
          segments: cleaned,
        });
      }
    } else {
      const cleanText = editDraftText.trim();
      if (cleanText) {
        actions.saveEditedTranscript({ text: cleanText });
      }
    }
    setIsEditingResult(false);
  }

  const showActivityStrip = state.isRecording || state.isLive || state.isProcessing || state.isExtractingVideoAudio;
  const stripMode = state.isRecording
    ? 'rec'
    : state.isLive
      ? 'live'
      : state.isExtractingVideoAudio
        ? state.videoExtractProgress !== null
          ? 'progress'
          : 'indeterminate'
        : state.progressDisplay.percent !== null
          ? 'progress'
          : 'indeterminate';
  const stripWidth = state.isRecording || state.isLive
    ? Math.max(4, Math.round(Math.min(1, state.micLevel) * 100))
    : state.isExtractingVideoAudio
      ? state.videoExtractProgress !== null
        ? Math.max(2, state.videoExtractProgress)
        : 0
      : state.progressDisplay.percent !== null
        ? Math.max(2, state.progressDisplay.percent)
        : 0;

  const liveStatusText = state.liveStopping
    ? 'Завершення обробки…'
    : state.activeLiveEngine === 'system'
      ? state.liveConnectionState === 'connecting'
        ? 'Підключення…'
        : state.liveConnectionState === 'restarting'
          ? 'Відновлення…'
          : state.liveSpeaking
            ? 'Фіксую мовлення'
            : 'Слухаю…'
      : state.liveModelPreparing
        ? state.liveModelProgress !== null
          ? `Слухаю · підготовка ${state.liveModelProgress}%`
          : 'Слухаю · підготовка…'
        : state.liveSpeaking
          ? 'Фіксую мовлення'
          : 'Слухаю…';

  const showWaitStage =
    state.stage === 'preparing' ||
    state.stage === 'transcribing' ||
    (state.stage === 'result' && holdWaitUnderlay);
  const showUnifiedHomeLive =
    state.stage === 'ready' ||
    state.stage === 'live' ||
    (state.stage === 'result' && !holdWaitUnderlay);
  const baseStageClass = showWaitStage ? 'transcribing' : showUnifiedHomeLive ? 'ready' : state.stage;

  function handleBackFromResult() {
    if (resultNav.exitMode === 'reverse-live') {
      setIsLiveReversing(true);
      setReverseFlipToken((n) => n + 1);
      if (liveReverseTimerRef.current !== null) window.clearTimeout(liveReverseTimerRef.current);
      liveReverseTimerRef.current = window.setTimeout(() => setIsLiveReversing(false), 450);
    }
    actions.startNewSession();
  }

  function handleDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDraggingFile(false);
    if (state.isBusy || !state.modelCapabilities.supportsFile) return;
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void actions.handleFileChange(file);
    }
  }

  return (
    <div ref={rootRef} className="pw-root">

      {/* Hidden native media element — mounted ONLY on ready screen so iOS Safari releases <video> buffers before Whisper runs */}
      {state.stage === 'ready' && state.filePreviewUrl && (
        state.selectedFileKind === 'video' ? (
          <video
            ref={(el) => { previewMediaRef.current = el; }}
            src={state.filePreviewUrl}
            preload="metadata"
            playsInline
            className="pw-visually-hidden"
            onEnded={() => setIsPreviewPlaying(false)}
            onPause={() => setIsPreviewPlaying(false)}
          />
        ) : (
          <audio
            ref={(el) => { previewMediaRef.current = el; }}
            src={state.filePreviewUrl}
            preload="metadata"
            onEnded={() => setIsPreviewPlaying(false)}
            onPause={() => setIsPreviewPlaying(false)}
          />
        )
      )}

      {/* Slim 2px activity indicator — visible ONLY during active progress or mic capture */}
      <div className={`pw-activity-track${showActivityStrip ? ' is-visible' : ''}`} aria-hidden="true">
        {showActivityStrip && (
          <div
            className={`pw-activity-fill is-${stripMode}`}
            style={stripMode === 'indeterminate' ? undefined : { width: `${stripWidth}%` }}
          />
        )}
      </div>

      {/* Native file input kept mounted so iOS Files picker receives AUDIO_FILE_ACCEPT and repeat picks fire onChange */}
      <input
        ref={fileInputRef}
        id="audio-file"
        name="audioFile"
        type="file"
        className="pw-visually-hidden"
        accept={state.audioFileAccept}
        onChange={(event) => {
          const picked = event.target.files?.[0];
          event.target.value = '';
          void actions.handleFileChange(picked);
        }}
        disabled={state.isBusy}
      />

      {/* Single-viewport progressive base stage */}
      <main
        className={`pw-stage pw-stage-${baseStageClass}${isLiveStage ? ' is-live-stage' : ''}${isDraggingFile ? ' is-dragging' : ''}${anyOverlayPushingBase ? ' is-drawer-pushed' : ''}${state.errorMessage ? ' has-error' : ''}`}
        aria-hidden={resultDrawer.visible}
        onDragOver={(event) => {
          if (state.isBusy || !state.modelCapabilities.supportsFile || state.stage === 'recording' || state.stage === 'live' || state.stage === 'result') return;
          event.preventDefault();
          setIsDraggingFile(true);
        }}
        onDragLeave={(event) => {
          if (event.currentTarget === event.target) {
            setIsDraggingFile(false);
          }
        }}
        onDrop={handleDrop}
      >
        {/* Contextual error banner with expressive error cat when on home screen */}
        {state.errorMessage && (
          <div className="pw-error-wrap" role="alert">
            {state.stage === 'ready' && <CatTheater scene={state.catScene} compact />}
            <div className="pw-banner is-error">
              <span>{state.errorMessage}</span>
              <div className="pw-banner-actions">
                {state.errorAction === 'pick-language' && (
                  <button
                    type="button"
                    className="pw-btn pw-btn-surface pw-btn-xs"
                    onClick={() => setSettingsOpen(true)}
                  >
                    Обрати мову
                  </button>
                )}
                {(state.errorAction === 'switch-to-whisper' || state.errorAction === 'pick-language') && (
                  <button
                    type="button"
                    className="pw-btn pw-btn-surface pw-btn-xs"
                    onClick={() => actions.selectLiveEngine('whisper')}
                  >
                    Перейти на Whisper
                  </button>
                )}
                {state.errorAction === 'switch-to-cpu' && (
                  <button
                    type="button"
                    className="pw-btn pw-btn-primary pw-btn-xs"
                    onClick={() => actions.selectDevicePreference('wasm')}
                  >
                    Перейти на CPU
                  </button>
                )}
                {(state.errorAction === 'open-partial' || state.errorAction === 'switch-to-cpu') &&
                  state.transcript && (
                    <button
                      type="button"
                      className="pw-btn pw-btn-surface pw-btn-xs"
                      onClick={actions.returnToResult}
                    >
                      Відкрити збережену частину
                    </button>
                  )}
                {state.canRetry && (
                  <button
                    type="button"
                    className="pw-btn pw-btn-surface pw-btn-xs"
                    onClick={() => void actions.retryLastAction()}
                  >
                    Спробувати ще раз
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
        {!state.errorMessage && state.micNotice && (
          <div className="pw-banner is-info" role="status">
            <span>{state.micNotice}</span>
            <button
              type="button"
              className="pw-banner-close"
              onClick={actions.dismissNotice}
              aria-label="Закрити повідомлення"
            >
              ×
            </button>
          </div>
        )}

        {/* STAGE: Unified interactive Home <-> Live Recording stage (or file confirmation) */}
        {showUnifiedHomeLive && (
          <section
            className={`pw-center-flow${state.selectedFile && !isLiveStage ? ' is-file-confirm' : ' is-home'}${isLiveStage ? ' is-live-morph' : ''}${isLiveReversing ? ' is-live-reversing' : ''}`}
            aria-labelledby={isLiveStage ? undefined : 'pw-home-title'}
            aria-label={isLiveStage ? 'Розпізнавання наживо' : undefined}
          >
            {state.selectedFile && !isLiveStage ? (
              <div className="pw-file-focus">
                {!state.errorMessage && (
                  <div className="pw-hero-heading">
                    <h1 id="pw-home-title">
                      {state.isExtractingVideoAudio ? 'Підготовка відео…' : 'Файл готовий'}
                    </h1>
                    <p>
                      {state.isExtractingVideoAudio
                        ? 'Витягую аудіодоріжку для розпізнавання'
                        : 'Прослухайте або розпочинайте розпізнавання'}
                    </p>
                  </div>
                )}

                <div className="pw-file-card">
                  <button
                    type="button"
                    className={`pw-preview-btn${isPreviewPlaying ? ' is-playing' : ''}${state.isExtractingVideoAudio ? ' is-loading' : ''}`}
                    onClick={() => void togglePreviewPlayback()}
                    disabled={state.isExtractingVideoAudio || !state.filePreviewUrl}
                    aria-label={
                      state.isExtractingVideoAudio
                        ? 'Витяг аудіо з відео ще триває'
                        : isPreviewPlaying
                          ? 'Пауза прослуховування'
                          : 'Прослухати файл'
                    }
                    title={
                      state.isExtractingVideoAudio
                        ? 'Витягую аудіо…'
                        : isPreviewPlaying
                          ? 'Пауза'
                          : 'Прослухати'
                    }
                  >
                    {state.isExtractingVideoAudio ? (
                      <span className="pw-mini-spinner" aria-hidden="true" />
                    ) : isPreviewPlaying ? (
                      <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">
                        <rect x="6" y="5" width="4" height="14" rx="1" />
                        <rect x="14" y="5" width="4" height="14" rx="1" />
                      </svg>
                    ) : (
                      <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor" aria-hidden="true">
                        <path d="M8 5.5v13l11-6.5-11-6.5z" />
                      </svg>
                    )}
                  </button>
                  <div className="pw-file-confirm-text">
                    <span className="pw-file-confirm-name">{state.selectedFile.name}</span>
                    <div className="pw-file-confirm-meta">
                      {state.selectedFileKind === 'video' && (
                        <span className="pw-media-kind-tag">Відео</span>
                      )}
                      {state.isExtractingVideoAudio ? (
                        <span className="pw-file-confirm-dur">
                          {state.videoExtractProgress !== null
                            ? `Витягую аудіо ${state.videoExtractProgress}%`
                            : 'Витягую аудіо…'}
                        </span>
                      ) : (
                        state.fileDuration !== null && (
                          <span className="pw-file-confirm-dur">{formatMediaDuration(state.fileDuration)}</span>
                        )
                      )}
                    </div>
                  </div>
                </div>

                <div className="pw-home-lang-bar">
                  <label htmlFor="home-file-language-select" className="pw-home-lang-label">Мова</label>
                  <select
                    id="home-file-language-select"
                    className="pw-home-lang-select"
                    value={state.selectedLanguage}
                    onChange={(event) => actions.selectLanguage(event.target.value)}
                    disabled={!state.appReady || state.isBusy}
                  >
                    {state.availableLanguages.map((language) => (
                      <option key={language.id} value={language.id}>
                        {language.id === 'auto' ? 'Авто' : language.label.split(' (')[0]}
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="button"
                  className="pw-btn pw-btn-primary pw-btn-hero"
                  onClick={() => {
                    stopPreviewPlayback();
                    void actions.handleStartFileTranscription();
                  }}
                  disabled={!state.canStartSelectedFile || !state.modelCapabilities.supportsFile}
                >
                  {state.isExtractingVideoAudio
                    ? state.videoExtractProgress !== null
                      ? `Витягую аудіо ${state.videoExtractProgress}%`
                      : 'Витягую аудіо…'
                    : 'Розпочати'}
                </button>

                <div className="pw-file-secondary-row">
                  <button
                    type="button"
                    className="pw-btn pw-btn-quiet pw-btn-compact"
                    onClick={() => {
                      stopPreviewPlayback();
                      fileInputRef.current?.click();
                    }}
                    disabled={state.isBusy}
                  >
                    Інший файл
                  </button>
                  <button
                    type="button"
                    className="pw-btn pw-btn-quiet pw-btn-compact"
                    onClick={() => {
                      stopPreviewPlayback();
                      actions.clearSelectedFile();
                    }}
                    disabled={state.isBusy}
                  >
                    ← Назад
                  </button>
                </div>
              </div>
            ) : (
              <>
                <div className="pw-hero-heading pw-home-chrome">
                  <span className="pw-brand-kicker">{state.appName}</span>
                  <h1 id="pw-home-title">Мовлення в текст</h1>
                  <p>Перетворіть голос на текст</p>
                </div>

                <div className={`pw-dual-actions${isLiveStage ? ' is-live-top' : ''}`}>
                  <button
                    type="button"
                    className="pw-action-file pw-home-chrome"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={!state.appReady || state.isBusy || !state.modelCapabilities.supportsFile}
                    aria-label="Файл — вибрати або перетягнути аудіо- чи відеофайл"
                    title={
                      !state.modelCapabilities.supportsFile
                        ? 'Обрана модель працює лише з мікрофоном'
                        : undefined
                    }
                    tabIndex={isLiveStage ? -1 : 0}
                  >
                    <span className="pw-dual-icon is-file" aria-hidden="true">
                      <svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M14 3v4a1 1 0 0 0 1 1h4" />
                        <path d="M17 21H7a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h7l5 5v11a2 2 0 0 1-2 2z" />
                        <path d="M12 17v-5" />
                        <path d="m9.5 14.5 2.5-2.5 2.5 2.5" />
                      </svg>
                    </span>
                    <span className="pw-dual-label">Файл</span>
                    {!state.modelCapabilities.supportsFile && (
                      <span className="pw-dual-sub">Недоступно</span>
                    )}
                  </button>

                  <span className="pw-action-or pw-home-chrome" aria-hidden="true">або</span>

                  <button
                    ref={recordBtnRef}
                    type="button"
                    className={`pw-action-record${isLiveStage ? ' is-recording-live' : ''}${state.liveStopping ? ' is-stopping' : ''}`}
                    onClick={() => {
                      if (recordBtnRef.current) {
                        const rect = recordBtnRef.current.getBoundingClientRect();
                        if (isLiveStage) {
                          liveBtnRectRef.current = rect;
                        } else {
                          homeBtnRectRef.current = rect;
                        }
                      }
                      stopPreviewPlayback();
                      void actions.handleLiveToggle();
                    }}
                    disabled={
                      isLiveStage
                        ? state.liveStopping
                        : !state.appReady || state.isBusy || !state.modelCapabilities.supportsLive
                    }
                    title={
                      !isLiveStage && !state.modelCapabilities.supportsLive
                        ? 'Для цієї конфігурації доступне лише розпізнавання файлів'
                        : undefined
                    }
                    aria-label={
                      isLiveStage
                        ? state.liveStopping
                          ? 'Завершення запису'
                          : 'Зупинити запис'
                        : 'Записати голос і бачити текст наживо'
                    }
                  >
                    <span className="pw-rec-face pw-rec-face-mic" aria-hidden={isLiveStage}>
                      <span className="pw-dual-icon is-record" aria-hidden="true">
                        <svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" strokeWidth="1.85" strokeLinecap="round" strokeLinejoin="round">
                          <rect x="9" y="2.5" width="6" height="11.5" rx="3" fill="currentColor" fillOpacity="0.18" />
                          <path d="M5.5 10.5v1a6.5 6.5 0 0 0 13 0v-1" />
                          <line x1="12" y1="18" x2="12" y2="21.5" />
                          <line x1="8.5" y1="21.5" x2="15.5" y2="21.5" />
                        </svg>
                      </span>
                      <span className="pw-dual-label">Записати</span>
                    </span>

                    <span className="pw-rec-face pw-rec-face-stop" aria-hidden={!isLiveStage}>
                      <span className="pw-rec-stop-glyph" aria-hidden="true" />
                      <span className="pw-rec-stop-label">
                        {state.liveStopping ? 'Фінал…' : 'Стоп'}
                      </span>
                    </span>
                  </button>
                </div>

                {!isLiveStage && state.availableLanguages.length > 0 && (
                  <div className="pw-home-lang-bar pw-home-chrome">
                    <label htmlFor="home-language-select" className="pw-home-lang-label">Мова</label>
                    <select
                      id="home-language-select"
                      className="pw-home-lang-select"
                      value={state.selectedLanguage}
                      onChange={(event) => actions.selectLanguage(event.target.value)}
                      disabled={!state.appReady || state.isBusy}
                    >
                      {state.availableLanguages.map((language) => (
                        <option key={language.id} value={language.id}>
                          {language.id === 'auto' ? 'Авто' : language.label.split(' (')[0]}
                        </option>
                      ))}
                    </select>
                  </div>
                )}

                {isLiveStage && (
                  <div className="pw-live-inline-workspace">
                    <div className="pw-live-meta-row">
                      <span className={`pw-dot is-live${state.liveSpeaking ? ' is-pulsing' : ''}`} aria-hidden="true" />
                      <span className="pw-live-engine-tag">
                        {state.activeLiveEngine === 'system' ? 'Системний' : 'Whisper'}
                      </span>
                      <span className="pw-sheet-status">{liveStatusText}</span>
                      <span className="pw-mono-timer">{formatClock(state.micSeconds)}</span>
                      {state.liveQueueCount > 0 && (
                        <span className="pw-queue-tag">В обробці: {state.liveQueueCount}</span>
                      )}
                    </div>

                    <div className="pw-live-stream">
                      {state.transcript ? (
                        <p className="pw-live-final">{state.transcript}</p>
                      ) : (
                        !state.liveInterimText && (
                          <p className="pw-live-placeholder">
                            {state.liveModelPreparing
                              ? 'Можете говорити вже зараз — перші фрази зберігаються й розпізнаються автоматично…'
                              : 'Говоріть у мікрофон — текст з’являтиметься тут…'}
                          </p>
                        )
                      )}
                      {state.liveInterimText && (
                        <p className="pw-live-interim" aria-live="polite">{state.liveInterimText}</p>
                      )}
                    </div>
                  </div>
                )}
              </>
            )}

            {/* Settings & History buttons ABOVE (thumb-friendly), non-clickable config status BELOW */}
            <div className="pw-meta-footer pw-home-chrome">
              <div className="pw-footer-btn-row">
                <button
                  type="button"
                  className="pw-settings-btn"
                  onClick={() => {
                    actions.refreshFlightLog();
                    setSettingsOpen(true);
                  }}
                  aria-expanded={settingsOpen}
                >
                  <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <circle cx="12" cy="12" r="3" />
                    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.08a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
                  </svg>
                  <span>Налаштування</span>
                </button>

                {state.history.length > 0 && (
                  <button
                    type="button"
                    className="pw-settings-btn"
                    onClick={() => {
                      setConfirmClearHistory(false);
                      setHistoryOpen(true);
                    }}
                    aria-expanded={historyOpen}
                  >
                    <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <circle cx="12" cy="12" r="9" />
                      <polyline points="12 7 12 12 15 14" />
                    </svg>
                    <span>Історія ({state.history.length})</span>
                  </button>
                )}
              </div>

              <div className="pw-config-readonly" aria-label="Поточні параметри розпізнавання">
                <span className="pw-config-primary">{state.configStatusParts.modelEngine}</span>
                <span className="pw-config-lang">{state.configStatusParts.languageLine}</span>
              </div>
            </div>

            {isDraggingFile && (
              <p className="pw-drop-hint" role="status">Відпустіть файл, щоб вибрати його</p>
            )}
          </section>
        )}

        {/* STAGE: Preparing or Transcribing — Apple iOS horizontal Push/Pop slide between Cat Theater and Live Partial Text */}
        {showWaitStage && (
          <section className="pw-wait-viewport" role="status" aria-live="polite">
            <div className={`pw-wait-slider${partialExpanded ? ' is-expanded' : ''}`}>
              {/* Pane 1: Cat Theater + honest progress + Stop + borderless faded bottom peek */}
              <div className={`pw-wait-pane pw-wait-pane-cat${partialExpanded ? ' is-pushed' : ''}`} aria-hidden={partialExpanded}>
                <CatTheater scene={state.catScene} />

                <div className="pw-progress-bar-wrap">
                  <div className="pw-progress-hero">
                    <div className="pw-progress-headline">
                      <p className="pw-progress-text">{state.progressDisplay.label}</p>
                      {state.progressDisplay.percent !== null && (
                        <span className="pw-progress-badge">{state.progressDisplay.percent}%</span>
                      )}
                    </div>
                    {state.progressDisplay.stepDetail && (
                      <p className="pw-wait-step">{state.progressDisplay.stepDetail}</p>
                    )}
                    <p className="pw-wait-meta">
                      {state.selectedFileName ? `${state.selectedFileName} · ` : ''}
                      {state.progressDisplay.phase === 'preparing' ? 'Лише при першому запуску' : state.waitHint}
                    </p>
                  </div>

                  {state.activity !== 'clearing-cache' && (
                    <div className="pw-wait-controls">
                      <button
                        type="button"
                        className="pw-btn pw-btn-stop-quiet pw-btn-compact"
                        onClick={actions.stopFileTranscription}
                        tabIndex={partialExpanded ? -1 : 0}
                      >
                        <span className="pw-stop-square" aria-hidden="true" />
                        Стоп
                      </button>
                    </div>
                  )}
                </div>

                {state.partialPreviewText && (
                  <button
                    type="button"
                    className="pw-partial-peek"
                    onClick={() => setPartialExpanded(true)}
                    tabIndex={partialExpanded ? -1 : 0}
                    aria-label="Розгорнути поточну розшифровку повністю"
                  >
                    <span className="pw-partial-peek-text">{state.partialPreviewText}</span>
                  </button>
                )}
              </div>

              {/* Pane 2: Full streaming transcript + prominent «Повернутись до кота» + compact progress & Stop */}
              <div className={`pw-wait-pane pw-wait-pane-text${partialExpanded ? ' is-expanded' : ''}`} aria-hidden={!partialExpanded}>
                <div className="pw-expanded-top-bar">
                  <button
                    type="button"
                    className="pw-cat-return-btn"
                    onClick={() => setPartialExpanded(false)}
                    tabIndex={partialExpanded ? 0 : -1}
                  >
                    <span aria-hidden="true">←</span>
                    <span>Повернутись до кота</span>
                  </button>

                  <div className="pw-expanded-status-pill">
                    <span className="pw-dot is-live is-pulsing" aria-hidden="true" />
                    <span>{state.progressDisplay.label}</span>
                    {state.progressDisplay.percent !== null && (
                      <span className="pw-progress-badge">{state.progressDisplay.percent}%</span>
                    )}
                  </div>

                  <div className="pw-wait-controls">
                    {state.transcript && (
                      <button
                        type="button"
                        className="pw-btn pw-btn-surface pw-btn-xs"
                        onClick={() => void actions.handleCopyTranscript('txt')}
                        tabIndex={partialExpanded ? 0 : -1}
                      >
                        Копіювати
                      </button>
                    )}
                    {state.activity !== 'clearing-cache' && (
                      <button
                        type="button"
                        className="pw-btn pw-btn-stop-quiet pw-btn-xs"
                        onClick={actions.stopFileTranscription}
                        tabIndex={partialExpanded ? 0 : -1}
                      >
                        <span className="pw-stop-square" aria-hidden="true" />
                        Стоп
                      </button>
                    )}
                  </div>
                </div>

                <div className="pw-partial-expanded-sheet" aria-label="Поточна розшифровка">
                  {readableParagraphs.map((paragraph, index) => (
                    <p key={index} className="pw-readable-paragraph">
                      {paragraph}
                    </p>
                  ))}
                  <p className="pw-partial-streaming-tail">Розпізнавання триває…</p>
                </div>
              </div>
            </div>
          </section>
        )}
      </main>

      {/* STAGE: Final transcript result — Apple iOS Push/Pop or Live-morph full-viewport layer */}
      {resultDrawer.mounted && (
        <div
          className={`pw-result-layer${resultDrawer.visible ? ' is-open' : ''}${resultInstantEnter ? ' is-instant' : ''}${isLiveResultMode ? ' is-from-live' : ''}${settingsDrawer.visible ? ' is-drawer-pushed' : ''}`}
          aria-hidden={!resultDrawer.visible}
        >
          <div className="pw-stage pw-stage-result">
            <section className="pw-workspace-sheet" aria-label="Готовий текст">
            <div className="pw-result-nav">
              <button
                type="button"
                className="pw-back-new-btn"
                onClick={handleBackFromResult}
              >
                <span aria-hidden="true">←</span>
                <span>{resultNav.backLabel}</span>
              </button>

              {isEditingTitle ? (
                <input
                  type="text"
                  name="resultTitle"
                  className="pw-result-title-input"
                  value={titleDraft}
                  maxLength={120}
                  autoFocus
                  aria-label="Назва розшифровки"
                  onFocus={(event) => event.currentTarget.select()}
                  onChange={(event) => setTitleDraft(event.target.value)}
                  onBlur={commitTitleEdit}
                  onKeyDown={(event) => {
                    if (event.key === 'Enter') {
                      event.preventDefault();
                      commitTitleEdit();
                    } else if (event.key === 'Escape') {
                      event.preventDefault();
                      cancelTitleEdit();
                    }
                  }}
                />
              ) : (
                <button
                  type="button"
                  className="pw-result-title-btn"
                  onClick={startEditingTitle}
                  title="Натисніть, щоб перейменувати"
                  aria-label={`Перейменувати розшифровку: ${state.resultSourceName || 'Голосовий запис'}`}
                >
                  <span className="pw-result-title-text">
                    {state.resultSourceName || 'Голосовий запис'}
                  </span>
                  <svg
                    className="pw-result-title-pencil"
                    viewBox="0 0 24 24"
                    width="13"
                    height="13"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="M12 20h9" />
                    <path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5z" />
                  </svg>
                </button>
              )}

              <button
                type="button"
                className="pw-icon-btn"
                onClick={() => setSettingsOpen(true)}
                aria-label="Налаштування"
                title="Налаштування"
              >
                <svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <circle cx="12" cy="12" r="3" />
                  <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h.08a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
                </svg>
              </button>
            </div>

            <div className="pw-sheet-bar">
              <div className="pw-sheet-tabs" role="tablist" aria-label="Формат перегляду">
                <button
                  type="button"
                  role="tab"
                  aria-selected={resultFormat === 'txt'}
                  className={`pw-tab${resultFormat === 'txt' ? ' is-active' : ''}`}
                  onClick={() => {
                    setIsEditingResult(false);
                    setResultFormat('txt');
                  }}
                >
                  Текст
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={resultFormat === 'timestamps'}
                  className={`pw-tab${resultFormat === 'timestamps' ? ' is-active' : ''}`}
                  onClick={() => {
                    setIsEditingResult(false);
                    setResultFormat('timestamps');
                  }}
                >
                  Таймкоди
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={resultFormat === 'srt'}
                  className={`pw-tab${resultFormat === 'srt' ? ' is-active' : ''}`}
                  onClick={() => {
                    setIsEditingResult(false);
                    setResultFormat('srt');
                  }}
                >
                  SRT
                </button>
              </div>

              <div className="pw-action-dock" role="toolbar" aria-label="Дії з текстом">
                {isEditingResult ? (
                  <>
                    <button
                      type="button"
                      className="pw-dock-btn"
                      onClick={cancelEditingResult}
                      aria-label="Скасувати редагування"
                      data-tooltip="Скасувати"
                    >
                      <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <line x1="18" y1="6" x2="6" y2="18" />
                        <line x1="6" y1="6" x2="18" y2="18" />
                      </svg>
                    </button>
                    <button
                      type="button"
                      className="pw-dock-btn is-primary"
                      onClick={commitEditedResult}
                      aria-label="Зберегти зміни"
                      data-tooltip="Зберегти"
                    >
                      <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <polyline points="20 6 9 17 4 12" />
                      </svg>
                    </button>
                  </>
                ) : (
                  <>
                    <button
                      type="button"
                      className="pw-dock-btn"
                      onClick={startEditingResult}
                      disabled={!state.transcript}
                      aria-label="Редагувати текст"
                      data-tooltip="Редагувати"
                    >
                      <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M12 20h9" />
                        <path d="M16.5 3.5a2.12 2.12 0 1 1 3 3L7 19l-4 1 1-4 12.5-12.5z" />
                      </svg>
                    </button>

                    <button
                      type="button"
                      className={`pw-dock-btn is-primary${copiedPulse ? ' is-copied' : ''}`}
                      onClick={() => void triggerCopyWithFeedback()}
                      disabled={!state.transcript}
                      aria-label={copiedPulse ? 'Скопійовано' : 'Копіювати текст'}
                      data-tooltip={copiedPulse ? 'Скопійовано' : 'Копіювати'}
                    >
                      {copiedPulse ? (
                        <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <polyline points="20 6 9 17 4 12" />
                        </svg>
                      ) : (
                        <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <rect x="9" y="9" width="12" height="12" rx="2.2" />
                          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
                        </svg>
                      )}
                    </button>

                    <div className="pw-download-wrap" ref={downloadMenuRef}>
                      <button
                        type="button"
                        className={`pw-dock-btn${downloadMenuOpen ? ' is-open' : ''}`}
                        onClick={() => setDownloadMenuOpen((open) => !open)}
                        aria-haspopup="menu"
                        aria-expanded={downloadMenuOpen}
                        aria-label="Завантажити файл"
                        data-tooltip="Завантажити"
                        disabled={!state.transcript}
                      >
                        <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                          <path d="M12 4v11" />
                          <path d="m7.5 11.5 4.5 4.5 4.5-4.5" />
                          <path d="M4 19.5h16" />
                        </svg>
                      </button>

                      {downloadMenuOpen && (
                        <div className="pw-download-menu" role="menu" aria-label="Формат завантаження">
                          <button type="button" role="menuitem" className="pw-menu-item" onClick={() => triggerDownload('txt')}>
                            <strong>TXT · Читабельний</strong>
                            <span>Відформатовані абзаци без таймкодів</span>
                          </button>
                          <button type="button" role="menuitem" className="pw-menu-item" onClick={() => triggerDownload('timestamps')}>
                            <strong>TXT · З таймкодами</strong>
                            <span>Репліки з мітками часу [00:00]</span>
                          </button>
                          <button type="button" role="menuitem" className="pw-menu-item" onClick={() => triggerDownload('srt')}>
                            <strong>SRT · Субтитри</strong>
                            <span>Для відеоредакторів і YouTube</span>
                          </button>
                          <button type="button" role="menuitem" className="pw-menu-item" onClick={() => triggerDownload('vtt')}>
                            <strong>VTT · WebVTT</strong>
                            <span>Субтитри для вебплеєрів</span>
                          </button>
                          <button type="button" role="menuitem" className="pw-menu-item" onClick={() => triggerDownload('md')}>
                            <strong>MD · Markdown</strong>
                            <span>Нотатка з заголовком і таймкодами</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </>
                )}
              </div>
            </div>

            {resultFormat === 'txt' && (
              isEditingResult ? (
                <textarea
                  id="transcript-output"
                  name="transcriptEdit"
                  className="pw-transcript-area pw-edit-area"
                  value={editDraftText}
                  onChange={(event) => setEditDraftText(event.target.value)}
                  role="tabpanel"
                  aria-label="Редагування тексту"
                  autoFocus
                />
              ) : (
                <div
                  id="transcript-output"
                  className="pw-readable-sheet"
                  role="tabpanel"
                  aria-label="Читабельний текст"
                  tabIndex={0}
                >
                  {readableParagraphs.map((paragraph, index) => (
                    <p key={index} className="pw-readable-paragraph">
                      {paragraph}
                    </p>
                  ))}
                </div>
              )
            )}

            {resultFormat === 'timestamps' && (
              isEditingResult ? (
                <ol className="pw-segments-list" role="tabpanel" aria-label="Редагування реплік із таймкодами">
                  {editDraftSegments.map((segment, index) => (
                    <li key={`${segment.start}-${index}`} className="pw-segment-item is-editing">
                      <span className="pw-segment-time">{formatShortTimestamp(segment.start)}</span>
                      <textarea
                        className="pw-segment-edit-input"
                        rows={2}
                        value={segment.text}
                        onChange={(event) => {
                          const nextVal = event.target.value;
                          setEditDraftSegments((prev) =>
                            prev.map((item, idx) => (idx === index ? { ...item, text: nextVal } : item)),
                          );
                        }}
                        aria-label={`Репліка ${formatShortTimestamp(segment.start)}`}
                      />
                    </li>
                  ))}
                </ol>
              ) : (
                <ol className="pw-segments-list" role="tabpanel" aria-label="Текст із таймкодами">
                  {normalizedCues.map((segment, index) => (
                    <li key={`${segment.start}-${index}`} className="pw-segment-item">
                      <span className="pw-segment-time">{formatShortTimestamp(segment.start)}</span>
                      <span className="pw-segment-body">
                        {showLanguageTags && segment.language && (
                          <strong className="pw-segment-lang">{segment.language}</strong>
                        )}
                        {segment.text}
                      </span>
                    </li>
                  ))}
                </ol>
              )
            )}

            {resultFormat === 'srt' && (
              <textarea
                id="transcript-output"
                name="transcriptSrt"
                className="pw-transcript-area is-mono"
                value={srtPreviewText}
                readOnly
                role="tabpanel"
                aria-label="Попередній перегляд SRT"
              />
            )}

            {state.showQualityUpgradeHint && (
              <div className="pw-quality-hint">
                <button
                  type="button"
                  className="pw-quality-hint-btn"
                  onClick={() => setSettingsOpen(true)}
                >
                  Спробуй іншу модель для кращого результату →
                </button>
              </div>
            )}
            </section>
          </div>
        </div>
      )}

      {/* Slide-over History Drawer (stays mounted behind Result so Back returns straight to History) */}
      {historyDrawer.mounted && (
        <div
          className={`pw-drawer-backdrop is-history${historyDrawer.visible ? ' is-open' : ''}`}
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              setHistoryOpen(false);
              setConfirmClearHistory(false);
            }
          }}
        >
          <aside
            className={`pw-drawer${historyDrawer.visible ? ' is-open' : ''}${historyPushedByResult ? ' is-under-result' : ''}`}
            role="dialog"
            aria-modal="true"
            aria-label="Історія розпізнавань"
            aria-hidden={historyPushedByResult}
          >
            <div className="pw-drawer-header">
              <h2>Історія</h2>
              <div className="pw-history-header-actions">
                {state.history.length > 0 && (
                  confirmClearHistory ? (
                    <>
                      <button
                        type="button"
                        className="pw-btn pw-btn-danger pw-btn-xs"
                        onClick={() => {
                          actions.clearHistory();
                          setConfirmClearHistory(false);
                          setHistoryOpen(false);
                        }}
                      >
                        Видалити все
                      </button>
                      <button
                        type="button"
                        className="pw-btn pw-btn-quiet pw-btn-xs"
                        onClick={() => setConfirmClearHistory(false)}
                      >
                        Ні
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="pw-btn pw-btn-quiet pw-btn-xs"
                      onClick={() => setConfirmClearHistory(true)}
                    >
                      Очистити все
                    </button>
                  )
                )}
                <button
                  type="button"
                  className="pw-icon-btn"
                  onClick={() => {
                    setHistoryOpen(false);
                    setConfirmClearHistory(false);
                  }}
                  aria-label="Закрити історію"
                >
                  ×
                </button>
              </div>
            </div>

            <div className="pw-drawer-body">
              {state.history.length === 0 ? (
                <p className="pw-field-note">Збережених результатів поки немає.</p>
              ) : (
                <ul className="pw-history-list">
                  {state.history.map((item) => (
                    <li key={item.id} className="pw-history-item">
                      <button
                        type="button"
                        className="pw-history-open"
                        onClick={() => {
                          stopPreviewPlayback();
                          setConfirmClearHistory(false);
                          setResultOrigin('history');
                          actions.openHistoryItem(item.id);
                        }}
                      >
                        <div className="pw-history-meta">
                          <span className="pw-history-source">{item.sourceName}</span>
                          <span className="pw-history-time">{formatHistoryTimestamp(item.createdAt)}</span>
                        </div>
                        <p className="pw-history-preview">{item.text}</p>
                      </button>
                      <button
                        type="button"
                        className="pw-history-delete"
                        onClick={() => actions.deleteHistoryItem(item.id)}
                        aria-label={`Видалити запис ${item.sourceName}`}
                        title="Видалити"
                      >
                        ×
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </aside>
        </div>
      )}

      {/* Slide-over Settings Drawer — 2026 grouped mobile-first design with progressive disclosure */}
      {settingsDrawer.mounted && (
        <div
          className={`pw-drawer-backdrop is-settings${settingsDrawer.visible ? ' is-open' : ''}`}
          onClick={(event) => {
            if (event.target === event.currentTarget) setSettingsOpen(false);
          }}
        >
          <aside className={`pw-drawer pw-drawer-settings${settingsDrawer.visible ? ' is-open' : ''}`} role="dialog" aria-modal="true" aria-label="Налаштування">
            <div className="pw-drawer-header">
              <h2>Налаштування</h2>
              <button
                type="button"
                className="pw-icon-btn"
                onClick={() => setSettingsOpen(false)}
                aria-label="Закрити налаштування"
              >
                ×
              </button>
            </div>

            <div className="pw-drawer-body pw-settings-body">
              {/* Group 1: Unified Model & Processing parameters */}
              <div className="pw-settings-group">
                <p className="pw-settings-group-title">Модель і обробка</p>
                <div className="pw-settings-card">
                  <div className="pw-settings-row pw-settings-row-stack">
                    <div className="pw-settings-row-head">
                      <label htmlFor="model-select" className="pw-settings-label">Модель</label>
                      <select
                        id="model-select"
                        name="modelId"
                        className="pw-settings-select"
                        value={state.activeModelId}
                        onChange={(event) => actions.selectModel(event.target.value)}
                        disabled={!state.catalog || state.isBusy}
                      >
                        {state.catalog?.models.map((model) => {
                          const cached = Boolean(state.modelCacheStatus?.cachedModelIds.includes(model.id));
                          const isMobile =
                            state.deviceProfile?.platform === 'ios' || state.deviceProfile?.platform === 'android';
                          const desktopOnly = isMobile && model.recommendedDevice === 'desktop' && !model.wgpuProfile;
                          return (
                            <option key={model.id} value={model.id}>
                              {formatModelListOptionLabel({
                                label: model.label,
                                cached,
                                desktopOnly,
                              })}
                            </option>
                          );
                        })}
                        <option
                          value={APPLE_SYSTEM_MODEL_ID}
                          disabled={!state.systemSpeechSupport.supported}
                        >
                          {formatModelListOptionLabel({
                            label: APPLE_SYSTEM_MODEL_LABEL,
                            isAppleSystem: true,
                            systemSpeechSupported: state.systemSpeechSupport.supported,
                          })}
                        </option>
                        {!state.catalog && <option value="">Завантаження…</option>}
                      </select>
                    </div>

                    <div className="pw-settings-model-meta">
                      <span
                        className={`pw-settings-subnote${
                          state.modelCapabilities.desktopOnlyOnMobile ||
                          (state.modelCapabilities.isAppleSystem && !state.systemSpeechSupport.supported)
                            ? ' is-warn'
                            : ''
                        }`}
                      >
                        {state.modelCapabilities.isAppleSystem
                          ? state.systemSpeechSupport.supported
                            ? 'Лише запис з мікрофона · системний рушій Apple'
                            : 'Доступно лише на пристроях Apple у Safari'
                          : state.modelCapabilities.isMwexActive
                            ? state.selectedModelCached
                              ? 'Збережена на пристрої · MWEX (GPU) · лише файли'
                              : 'Завантажиться при першому запуску · MWEX (GPU) · лише файли'
                            : state.modelCapabilities.desktopOnlyOnMobile
                              ? 'Рекомендовано для ПК · на телефоні може бракувати пам’яті'
                              : state.selectedModelCached || state.modelReady
                                ? 'Збережена на пристрої'
                                : 'Завантажиться при запуску'}
                      </span>
                      {!state.modelCapabilities.isAppleSystem &&
                        !state.modelCapabilities.isMwexActive &&
                        state.modelAvailability.showDownloadButton && (
                          <button
                            type="button"
                            className="pw-settings-inline-btn"
                            onClick={() => {
                              setSettingsOpen(false);
                              actions.handleLoadModel();
                            }}
                            disabled={!state.selectedModel || state.isBusy}
                          >
                            Завантажити
                          </button>
                        )}
                    </div>
                  </div>

                  <div className="pw-settings-row">
                    <label htmlFor="device-select" className="pw-settings-label">Обчислення</label>
                    <select
                      id="device-select"
                      name="devicePreference"
                      className="pw-settings-select"
                      value={state.modelCapabilities.isAppleSystem ? 'system-apple' : state.devicePreference}
                      onChange={(event) => {
                        const next = event.target.value;
                        if (next === 'system-apple') return;
                        actions.selectDevicePreference(next as DevicePreference);
                      }}
                      disabled={state.isBusy || state.modelCapabilities.isAppleSystem}
                    >
                      {state.modelCapabilities.computeOptions.map((option) => (
                        <option key={option.id} value={option.id} disabled={!option.enabled}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="pw-settings-row pw-settings-row-stack">
                    <div className="pw-settings-row-head">
                      <span className="pw-settings-label" id="pw-depth-label">Глибина аналізу</span>
                      <div
                        className="pw-segmented"
                        role="radiogroup"
                        aria-labelledby="pw-depth-label"
                      >
                        {state.modelCapabilities.analysisDepthOptions.map((option) => {
                          const accurateOption = state.modelCapabilities.analysisDepthOptions.find(
                            (o) => o.id === 'accurate',
                          );
                          const effectiveQuality = accurateOption?.enabled ? state.decodingQuality : 'standard';
                          const active = effectiveQuality === option.id;
                          return (
                            <button
                              key={option.id}
                              type="button"
                              role="radio"
                              aria-checked={active}
                              className={`pw-segmented-btn${active ? ' is-active' : ''}`}
                              onClick={() => actions.selectDecodingQuality(option.id)}
                              disabled={state.isBusy || !option.enabled}
                            >
                              {option.label}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                    {state.decodingQuality === 'accurate' &&
                      state.modelCapabilities.analysisDepthOptions.some((o) => o.id === 'accurate' && o.enabled) && (
                        <span className="pw-settings-subnote">
                          Перевіряє кілька гіпотез для складної мови, працює довше
                        </span>
                      )}
                  </div>

                  <div className="pw-settings-row">
                    <label htmlFor="live-vad-select" className="pw-settings-label">Визначення пауз</label>
                    <select
                      id="live-vad-select"
                      name="liveVadPreference"
                      className="pw-settings-select"
                      value={state.modelCapabilities.isAppleSystem ? 'system-apple' : state.liveVadPreference}
                      onChange={(event) => {
                        const next = event.target.value;
                        if (next === 'system-apple') return;
                        actions.selectLiveVadPreference(next as LiveVadPreference);
                      }}
                      disabled={state.isBusy || state.modelCapabilities.isAppleSystem}
                    >
                      {state.modelCapabilities.vadOptions.map((option) => (
                        <option key={option.id} value={option.id} disabled={!option.enabled}>
                          {option.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="pw-settings-row">
                    <label htmlFor="ui-language-select" className="pw-settings-label">Мова інтерфейсу</label>
                    <select
                      id="ui-language-select"
                      className="pw-settings-select"
                      value="uk"
                      disabled
                    >
                      <option value="uk">Українська</option>
                    </select>
                  </div>
                </div>
                <p className="pw-settings-footnote">
                  ↓ — ще не завантажено, ✓ — збережено. Тримайте в кеші лише потрібну модель.
                </p>
              </div>

              {/* Group 2: Cache */}
              <div className="pw-settings-group">
                <p className="pw-settings-group-title">Кеш</p>
                <div className="pw-settings-card">
                  <div className="pw-settings-row">
                    <div className="pw-settings-storage-info">
                      <span className="pw-settings-label">Зайнято</span>
                      {state.storageSummary?.supported && (
                        <span className="pw-settings-subnote">{state.storageSummary.usageLabel}</span>
                      )}
                    </div>
                    <div className="pw-settings-inline-actions">
                      <button
                        type="button"
                        className={`pw-settings-inline-btn${state.confirmFullReset ? ' is-danger' : ''}`}
                        onClick={() => void actions.handleFullReset()}
                        disabled={state.isBusy}
                      >
                        {state.confirmFullReset ? 'Підтвердити' : 'Очистити'}
                      </button>
                      {state.confirmFullReset && (
                        <button
                          type="button"
                          className="pw-settings-inline-btn"
                          onClick={actions.cancelFullReset}
                          disabled={state.isBusy}
                        >
                          Скасувати
                        </button>
                      )}
                    </div>
                  </div>
                </div>

                {state.modelCacheStatus?.accessible === false && state.modelCacheStatus.errorMessage && (
                  <p className="pw-inline-warn">{state.modelCacheStatus.errorMessage}</p>
                )}

                {state.modelCacheStatus?.accessible &&
                  state.modelCacheStatus.totalCacheEntries === 0 &&
                  state.storageSummary !== null &&
                  state.storageSummary.usageBytes !== null &&
                  state.storageSummary.usageBytes > 10 * 1024 * 1024 && (
                    <p className="pw-inline-warn">
                      Кеш уже порожній — Safari оновлює лічильник із затримкою. Перевідкрийте вкладку, щоб побачити оновлений обсяг.
                    </p>
                  )}

                {state.deviceProfile?.platform === 'ios' && !state.storageSummary?.isStandalone && (
                  <p className="pw-settings-footnote">
                    Додайте сайт на екран «Початок», щоб Safari не очищав збережені моделі.
                  </p>
                )}

                {state.showCertGuide && (
                  <div className="pw-cert-box">
                    <p className="pw-cert-title">Локальний HTTPS-сертифікат</p>
                    <a
                      className="pw-btn pw-btn-surface pw-btn-compact"
                      href={resolveAppPath('/certs/rootCA.crt', import.meta.env.BASE_URL)}
                    >
                      Завантажити rootCA.crt
                    </a>
                    {state.deviceProfile?.platform === 'ios' ? (
                      <ol className="pw-cert-steps">
                        <li>Завантажте профіль у Safari та встановіть у Налаштування → Профіль завантажено.</li>
                        <li>Увімкніть довіру: Загальні → Про цей пристрій → Довіра сертифікатам.</li>
                      </ol>
                    ) : state.deviceProfile?.platform === 'android' ? (
                      <ol className="pw-cert-steps">
                        <li>Налаштування → Безпека → Встановити з пам’яті → Сертифікат ЦС (CA).</li>
                        <li>Перезапустіть Chrome.</li>
                      </ol>
                    ) : (
                      <ol className="pw-cert-steps">
                        <li>Відкрийте <code>rootCA.crt</code> → Встановити → Довірені кореневі центри сертифікації.</li>
                        <li>Перезапустіть браузер і оновіть сторінку.</li>
                      </ol>
                    )}
                  </div>
                )}
              </div>

              {/* Group 3: Diagnostics */}
              <details className="pw-advanced-details">
                <summary className="pw-advanced-summary">
                  <span>Діагностика</span>
                  <svg className="pw-advanced-chevron" viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </summary>

                <div className="pw-advanced-content">
                  <div className="pw-advanced-meta">
                    {state.deviceProfile && (
                      <p className="pw-field-note">Пристрій: {state.deviceProfile.summaryLabel}</p>
                    )}

                    {state.segmentDiagnostics && (
                      <details className="pw-diag-details">
                        <summary>Діагностика сегментів</summary>
                        <DiagnosticList title={`VAD · ${state.segmentDiagnostics.vadSegments.length}`} segments={state.segmentDiagnostics.vadSegments} />
                        <DiagnosticList title={`Whisper · ${state.segmentDiagnostics.inferenceSegments.length}`} segments={state.segmentDiagnostics.inferenceSegments} />
                      </details>
                    )}

                    <div className="pw-flight-log-box">
                      <div className="pw-flight-log-head">
                        <span className="pw-flight-log-title">Журнал діагностики</span>
                        {state.flightLogCrashDetected && (
                          <span className="pw-flight-log-badge">Виявлено збій</span>
                        )}
                      </div>
                      <pre className="pw-flight-log-pre" aria-label="Журнал діагностики">{state.flightLogText}</pre>
                      <div className="pw-flight-log-actions">
                        <button
                          type="button"
                          className="pw-settings-inline-btn pw-flight-log-send"
                          onClick={() => void actions.sendFlightLogToServer()}
                          disabled={state.flightLogSending}
                        >
                          {state.flightLogSending ? 'Відправка…' : 'Відправити логи на сервер'}
                        </button>
                        <button
                          type="button"
                          className="pw-settings-inline-btn"
                          onClick={() => void actions.copyFlightLog()}
                        >
                          Копіювати
                        </button>
                        <button
                          type="button"
                          className="pw-settings-inline-btn"
                          onClick={actions.clearFlightLog}
                        >
                          Очистити
                        </button>
                      </div>
                      {state.flightLogNotice && (
                        <p className="pw-field-note pw-flight-log-notice" role="status">{state.flightLogNotice}</p>
                      )}
                    </div>
                  </div>
                </div>
              </details>
            </div>
          </aside>
        </div>
      )}

      {/* First-time privacy notice before starting System Recognition */}
      {state.systemSpeechPrivacyPromptOpen && (
        <div
          className="pw-modal-backdrop"
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              actions.dismissSystemSpeechPrivacyPrompt(false);
            }
          }}
        >
          <div className="pw-modal-card" role="dialog" aria-modal="true" aria-labelledby="pw-sys-privacy-title">
            <h3 id="pw-sys-privacy-title">Системне розпізнавання</h3>
            <p>{state.systemSpeechPrivacyNotice}</p>
            <div className="pw-modal-actions">
              <button
                type="button"
                className="pw-btn pw-btn-primary pw-btn-compact"
                onClick={() => void actions.acceptSystemSpeechNoticeAndStart()}
              >
                Продовжити
              </button>
              <button
                type="button"
                className="pw-btn pw-btn-surface pw-btn-compact"
                onClick={() => actions.dismissSystemSpeechPrivacyPrompt(true)}
              >
                Залишити Whisper
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function DiagnosticList({ title, segments }: { title: string; segments: AudioSegmentDiagnostic[] }) {
  return (
    <div className="pw-diag-group">
      <h4>{title}</h4>
      {segments.length === 0 ? (
        <p className="pw-field-note">Сегментів не знайдено.</p>
      ) : (
        <ol className="pw-diag-list">
          {segments.map((segment) => (
            <li key={segment.number}>
              <span>#{segment.number}</span>
              <span>{segment.durationSeconds.toFixed(2)} с</span>
              <span>RMS {segment.rms.toFixed(5)}</span>
              {segment.language && <span>{segment.language}</span>}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
