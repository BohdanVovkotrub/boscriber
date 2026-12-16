export const DEFAULT_WORKER_DISPOSE_TIMEOUT_MS: number;

export interface WorkerDisposeOutcome {
  graceful: boolean;
  forcedTerminate: boolean;
  timedOut: boolean;
}

export interface DisposableWorkerLike {
  postMessage: (message: unknown) => void;
  terminate?: () => void;
  addEventListener?: (type: string, listener: (event: MessageEvent) => void) => void;
  removeEventListener?: (type: string, listener: (event: MessageEvent) => void) => void;
}

export function disposeWorkerGracefully(
  worker: DisposableWorkerLike | null | undefined,
  options?: {
    timeoutMs?: number;
    disposeMessage?: unknown;
    isDisposedMessage?: (data: unknown) => boolean;
  },
): Promise<WorkerDisposeOutcome>;

export function completeWorkerSelfDispose(options?: {
  release?: () => Promise<void> | void;
  postMessage?: (message: unknown) => void;
  closeWorker?: () => void;
}): Promise<void>;
