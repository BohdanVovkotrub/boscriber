export interface LiveQueueTask {
  utteranceId: number;
  startSeconds: number;
  endSeconds: number;
  audio: Float32Array;
  isInterim?: boolean;
}

export interface LiveQueueState {
  pendingFinalCount: number;
  isBusy: boolean;
  isInterimRunning: boolean;
  interimEnabled: boolean;
}

export interface LiveTranscriptionQueue<TResult = unknown> {
  enqueueFinal(task: Omit<LiveQueueTask, 'isInterim'>): void;
  requestInterim(task: Omit<LiveQueueTask, 'isInterim'>): boolean;
  setInterimEnabled(enabled: boolean): void;
  isInterimEnabled(): boolean;
  getPendingFinalCount(): number;
  waitUntilIdle(): Promise<void>;
  cancel(): void;
}

export function createLiveTranscriptionQueue<TResult = unknown>(options: {
  runTask: (task: LiveQueueTask) => Promise<TResult>;
  onFinalResult?: (result: TResult, task: LiveQueueTask) => void;
  onInterimResult?: (result: TResult, task: LiveQueueTask) => void;
  onQueueChange?: (state: LiveQueueState) => void;
  onError?: (error: unknown, task: LiveQueueTask) => void;
  interimEnabled?: boolean;
}): LiveTranscriptionQueue<TResult>;
