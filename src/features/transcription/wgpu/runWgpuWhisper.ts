import type { WgpuModelProfile } from '../../models/modelCatalog';

export interface WgpuTranscriptSegment {
  start: number;
  end: number;
  text: string;
  language?: string;
}

export interface WgpuInputSegment {
  absoluteStart: number;
  absoluteEnd: number;
  audio: Float32Array;
}

export interface RunWgpuWhisperOptions {
  profile: WgpuModelProfile;
  segments: WgpuInputSegment[];
  language: string | null;
  signal?: AbortSignal;
  onStatus?: (status: string) => void;
  onDownloadProgress?: (percent: number) => void;
  onProgress?: (percent: number) => void;
  onPartial?: (segment: WgpuTranscriptSegment, completedSegments: number, totalSegments: number) => void;
}

let sharedWgpuWorker: Worker | null = null;

function getOrCreateWgpuWorker(): Worker {
  if (!sharedWgpuWorker) {
    sharedWgpuWorker = new Worker(new URL('./wgpuWhisper.worker.js', import.meta.url), {
      type: 'module',
    });
  }
  return sharedWgpuWorker;
}

export function disposeSharedWgpuWorker(): void {
  if (!sharedWgpuWorker) return;
  const w = sharedWgpuWorker;
  sharedWgpuWorker = null;
  try {
    w.postMessage({ type: 'dispose' });
  } catch {
    // Ignore
  }
  window.setTimeout(() => {
    try {
      w.terminate();
    } catch {
      // Ignore
    }
  }, 400);
}

export function runWgpuWhisperSegments(options: RunWgpuWhisperOptions): Promise<{
  stopped: boolean;
  segments: WgpuTranscriptSegment[];
}> {
  const { profile, segments, language, signal, onStatus, onDownloadProgress, onProgress, onPartial } = options;
  if (signal?.aborted) {
    return Promise.resolve({ stopped: true, segments: [] });
  }

  const worker = getOrCreateWgpuWorker();

  return new Promise((resolve, reject) => {
    const onAbort = () => {
      worker.postMessage({ type: 'stop' });
    };
    const onVisibility = () => {
      if (document.visibilityState === 'hidden') {
        worker.postMessage({ type: 'pause' });
      } else {
        worker.postMessage({ type: 'resume' });
      }
    };

    const cleanup = () => {
      worker.removeEventListener('message', onMessage);
      worker.removeEventListener('error', onError);
      signal?.removeEventListener('abort', onAbort);
      document.removeEventListener('visibilitychange', onVisibility);
    };

    const onMessage = (event: MessageEvent) => {
      const msg = event.data;
      if (!msg || typeof msg !== 'object') return;
      if (msg.type === 'status') {
        onStatus?.(msg.status);
      } else if (msg.type === 'download-progress') {
        onDownloadProgress?.(msg.percent);
      } else if (msg.type === 'progress') {
        onProgress?.(msg.percent);
      } else if (msg.type === 'segment') {
        onPartial?.(msg.segment, msg.completedSegments, msg.totalSegments);
      } else if (msg.type === 'complete') {
        cleanup();
        resolve({ stopped: Boolean(msg.stopped), segments: msg.segments ?? [] });
      } else if (msg.type === 'error') {
        cleanup();
        disposeSharedWgpuWorker();
        reject(new Error(msg.message || 'Помилка WebGPU-розпізнавання.'));
      }
    };

    const onError = (event: ErrorEvent) => {
      cleanup();
      disposeSharedWgpuWorker();
      reject(new Error(event.message || 'Фоновий потік WebGPU-розпізнавання аварійно завершився.'));
    };

    worker.addEventListener('message', onMessage);
    worker.addEventListener('error', onError);
    signal?.addEventListener('abort', onAbort, { once: true });
    document.addEventListener('visibilitychange', onVisibility);

    worker.postMessage({
      type: 'transcribe-segments',
      profile,
      segments,
      language,
    });
  });
}
