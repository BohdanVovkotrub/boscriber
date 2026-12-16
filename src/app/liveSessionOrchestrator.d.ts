import type { LiveVadEngine } from '../features/device/deviceProfile';
import type { LiveCaptureHandle, LiveUtterancePayload } from '../features/transcription/microphoneCapture';

export const DEFAULT_MAX_LIVE_BUFFERED_SECONDS: number;

export interface LiveSegmentTask extends LiveUtterancePayload {
  isInterim: boolean;
}

export interface LiveSegmentOutput {
  utteranceId: number;
  isInterim: boolean;
  startSeconds: number;
  endSeconds: number;
  text: string;
  language?: string;
  device: 'webgpu' | 'wasm';
}

export interface OrchestratedLiveSession {
  activeVadEngine: LiveVadEngine;
  stop: () => Promise<void>;
  abort: () => Promise<void>;
  getPendingCount: () => number;
}

export function startOrchestratedLiveSession(options: {
  sampleRate?: number;
  maxBufferedSeconds?: number;
  startCapture: (callbacks: {
    isInterimEnabled: () => boolean;
    onUtteranceFinal: (payload: LiveUtterancePayload) => void;
    onUtteranceInterim: (payload: LiveUtterancePayload) => void;
    onUtteranceDiscard: (utteranceId: number) => void;
    onVadFallback: (reason: string) => void;
    onInterrupted: (reason: string) => void;
  }) => Promise<LiveCaptureHandle>;
  ensureModelLoaded: () => Promise<'webgpu' | 'wasm'>;
  transcribeSegment: (task: LiveSegmentTask, device: 'webgpu' | 'wasm') => Promise<LiveSegmentOutput>;
  onModelStateChange?: (state: 'preparing' | 'ready' | 'error') => void;
  onFinalResult?: (result: LiveSegmentOutput) => void;
  onInterimChange?: (text: string) => void;
  onQueueChange?: (state: {
    pendingFinalCount: number;
    isBusy: boolean;
    isInterimRunning: boolean;
    interimEnabled: boolean;
  }) => void;
  onDeviceChange?: (device: 'webgpu' | 'wasm') => void;
  onVadFallback?: (reason: string) => void;
  onBufferLimitReached?: (reason: string) => void;
  onSegmentError?: (error: unknown) => void;
  onFatalError?: (error: Error) => void;
  onAutoStopped?: (reason?: string) => void;
}): Promise<OrchestratedLiveSession>;
