export type SystemSpeechSessionState =
  | 'connecting'
  | 'listening'
  | 'restarting'
  | 'stopping'
  | 'stopped';

export interface SystemSpeechSupport {
  supported: boolean;
  apiSupported: boolean;
  appleDevice: boolean;
  apiName: 'SpeechRecognition' | 'webkitSpeechRecognition' | null;
  constructor: (new () => SpeechRecognitionLike) | null;
  reason: 'unsupported-platform' | 'unsupported-browser' | null;
}

export interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  start: () => void;
  stop: () => void;
  abort: () => void;
  onstart: (() => void) | null;
  onspeechstart: (() => void) | null;
  onspeechend: (() => void) | null;
  onresult: ((event: SpeechRecognitionResultEventLike) => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onend: (() => void) | null;
}

export interface SpeechRecognitionResultEventLike {
  resultIndex?: number;
  results: ArrayLike<{
    isFinal: boolean;
    0?: { transcript?: string };
  }>;
}

export interface SystemSpeechFinalResult {
  utteranceId: number;
  startSeconds: number;
  endSeconds: number;
  text: string;
  language: string;
}

export interface SystemSpeechSessionHandle {
  engine: 'system';
  lang: string;
  stop: () => Promise<void>;
  abort: () => Promise<void>;
  getState: () => SystemSpeechSessionState;
}

export const SYSTEM_SPEECH_PRIVACY_NOTICE: string;

export function isAppleDevice(nav?: Partial<Navigator> | null): boolean;

export function detectSystemSpeechSupport(
  globalObj?: typeof globalThis | Record<string, unknown>,
  options?: { appleOnly?: boolean; nav?: Partial<Navigator> | null },
): SystemSpeechSupport;

export function resolveSpeechRecognitionLang(languageId?: string | null): string | null;

export function mapSystemSpeechError(errorCode?: string | null): {
  code: string;
  recoverable: boolean;
  suggestWhisper: boolean;
  message: string;
};

export function splitTimedTranscript(
  rawText: string,
  wordTimeline?: number[],
  fallbackStartSec?: number,
  fallbackEndSec?: number,
): Array<{ startSeconds: number; endSeconds: number; text: string }>;

export function startSystemSpeechSession(options: {
  lang?: string | null;
  languageId?: string;
  globalObj?: typeof globalThis | Record<string, unknown>;
  appleOnly?: boolean;
  nav?: Partial<Navigator> | null;
  continuous?: boolean;
  restartDelayMs?: number;
  stopTimeoutMs?: number;
  maxConsecutiveEmptyRestarts?: number;
  dedupWindowMs?: number;
  tickIntervalMs?: number;
  now?: () => number;
  onStateChange?: (state: SystemSpeechSessionState) => void;
  onSpeechState?: (speaking: boolean) => void;
  onTick?: (seconds: number) => void;
  onInterimChange?: (text: string) => void;
  onFinalResult?: (result: SystemSpeechFinalResult) => void;
  onFatalError?: (error: Error & { code?: string; suggestWhisper?: boolean }) => void;
  onAutoStopped?: (reason?: string) => void;
}): Promise<SystemSpeechSessionHandle>;
