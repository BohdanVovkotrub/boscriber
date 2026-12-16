import { decodeAndResampleArrayBuffer, decodeAndResampleAudio, readAudioDuration } from './audio';
import { trimSampleToWindow } from './windowedAudio.js';
import type {
  VideoExtractWorkerRequest,
  VideoExtractWorkerResponse,
} from './videoExtract.worker';

export class NoAudioTrackError extends Error {
  constructor(message = 'У цьому медіафайлі немає аудіодоріжки.') {
    super(message);
    this.name = 'NoAudioTrackError';
  }
}

export interface VideoProbeResult {
  durationSeconds: number;
  canStreamDecode: boolean;
  canSlicePackets: boolean;
  audioCodec: string | null;
}

function throwIfAborted(signal?: AbortSignal) {
  if (signal?.aborted) {
    throw new DOMException('Операцію скасовано.', 'AbortError');
  }
}

/**
 * Runs a single operation inside a disposable Web Worker and immediately terminates
 * the Worker upon completion or abort so iOS Safari / mobile WebKit reclaims 100%
 * of Mediabunny and WebCodecs memory before Whisper/Silero run.
 */
function runDisposableExtractWorker(
  request: VideoExtractWorkerRequest,
  signal?: AbortSignal,
): Promise<VideoExtractWorkerResponse> {
  throwIfAborted(signal);

  return new Promise<VideoExtractWorkerResponse>((resolve, reject) => {
    const worker = new Worker(new URL('./videoExtract.worker.ts', import.meta.url), {
      type: 'module',
    });

    const cleanup = () => {
      signal?.removeEventListener('abort', onAbort);
      worker.onmessage = null;
      worker.onerror = null;
      worker.terminate();
    };

    const onAbort = () => {
      cleanup();
      reject(new DOMException('Операцію скасовано.', 'AbortError'));
    };

    signal?.addEventListener('abort', onAbort, { once: true });

    worker.onmessage = (event: MessageEvent<VideoExtractWorkerResponse>) => {
      const response = event.data;
      cleanup();
      resolve(response);
    };

    worker.onerror = (event) => {
      cleanup();
      reject(new Error(event.message || 'Помилка у фоновому потоці обробки відео.'));
    };

    worker.postMessage(request);
  });
}

function readVideoDurationViaElement(file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video');
    const objectUrl = URL.createObjectURL(file);

    const cleanup = () => {
      URL.revokeObjectURL(objectUrl);
      video.removeAttribute('src');
      video.load();
    };

    video.preload = 'metadata';
    video.muted = true;
    video.playsInline = true;
    video.onloadedmetadata = () => {
      const duration = video.duration;
      cleanup();
      if (!Number.isFinite(duration) || duration <= 0) {
        reject(new Error('Не вдалося визначити тривалість відеофайлу.'));
        return;
      }
      resolve(duration);
    };
    video.onerror = () => {
      cleanup();
      reject(new Error('Браузер не зміг прочитати метадані цього відеофайлу.'));
    };
    video.src = objectUrl;
  });
}

/**
 * Lazily inspects an audio or video file (in a disposable Worker) to verify it has an audio track,
 * read its duration, and check whether streaming window-by-window decoding (WebCodecs or packet-slicing)
 * is available.
 */
export async function probeMediaAudio(
  file: File,
  options: { signal?: AbortSignal; isAudioFile?: boolean; knownDurationSeconds?: number | null } = {},
): Promise<VideoProbeResult> {
  const { signal, isAudioFile = false, knownDurationSeconds = null } = options;
  const safeKnownDuration =
    typeof knownDurationSeconds === 'number' && Number.isFinite(knownDurationSeconds) && knownDurationSeconds > 0
      ? knownDurationSeconds
      : 0;
  throwIfAborted(signal);

  try {
    const response = await runDisposableExtractWorker({ type: 'probe', file }, signal);
    if (response.type === 'no-audio') {
      throw new NoAudioTrackError();
    }
    if (response.type === 'probe-result') {
      let durationSeconds = response.durationSeconds > 0 ? response.durationSeconds : safeKnownDuration;
      if (durationSeconds <= 0) {
        durationSeconds = isAudioFile
          ? await readAudioDuration(file).catch(() => 0)
          : await readVideoDurationViaElement(file).catch(() => 0);
      }
      return {
        durationSeconds,
        canStreamDecode: response.canStreamDecode && durationSeconds > 0,
        canSlicePackets: response.canSlicePackets && durationSeconds > 0,
        audioCodec: response.audioCodec,
      };
    }
  } catch (error) {
    if (error instanceof NoAudioTrackError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
  }

  // Fallback metadata probe when container isn't parsed by Mediabunny
  const durationSeconds =
    safeKnownDuration > 0
      ? safeKnownDuration
      : isAudioFile
        ? await readAudioDuration(file)
        : await readVideoDurationViaElement(file);
  throwIfAborted(signal);
  return { durationSeconds, canStreamDecode: false, canSlicePackets: false, audioCodec: null };
}

export async function probeVideoFile(
  file: File,
  options: { signal?: AbortSignal } = {},
): Promise<VideoProbeResult> {
  return probeMediaAudio(file, { ...options, isAudioFile: false });
}

async function extractPacketSlicedAudioWindow(
  file: File,
  options: {
    startSeconds: number;
    endSeconds: number;
    targetSampleRate: number;
    signal?: AbortSignal;
  },
): Promise<Float32Array> {
  const { startSeconds, endSeconds, targetSampleRate, signal } = options;
  const response = await runDisposableExtractWorker(
    {
      type: 'extract-encoded-window',
      file,
      startSeconds,
      endSeconds,
    },
    signal,
  );

  if (response.type === 'no-audio') {
    throw new NoAudioTrackError();
  }
  if (response.type !== 'encoded-window-result') {
    throw new Error(
      response.type === 'error'
        ? response.message
        : 'Не вдалося вирізати фрагмент аудіофайлу.',
    );
  }
  if (response.buffer.byteLength === 0) {
    return new Float32Array(0);
  }

  throwIfAborted(signal);
  const decoded = await decodeAndResampleArrayBuffer(response.buffer, targetSampleRate);
  throwIfAborted(signal);

  const trimmed = trimSampleToWindow(decoded, {
    sampleTimestamp: response.sliceStartSeconds,
    sampleRate: targetSampleRate,
    windowStart: startSeconds,
    windowEnd: endSeconds,
  });
  return trimmed.slice();
}

/**
 * Extracts ONLY `[startSeconds, endSeconds]` as 16 kHz mono Float32 PCM inside a
 * disposable Worker and terminates it immediately to keep mobile RAM flat (~4 MB/window).
 * Supports both WebCodecs `AudioSampleSink` and packet-sliced `AudioContext` fallback (e.g. MP3 on iOS Safari).
 */
export async function extractVideoAudioWindow(
  file: File,
  options: {
    startSeconds: number;
    endSeconds: number;
    targetSampleRate: number;
    preferPacketSlice?: boolean;
    allowPacketSliceFallback?: boolean;
    signal?: AbortSignal;
  },
): Promise<Float32Array> {
  const {
    startSeconds,
    endSeconds,
    targetSampleRate,
    preferPacketSlice = false,
    allowPacketSliceFallback = false,
    signal,
  } = options;

  if (preferPacketSlice) {
    return extractPacketSlicedAudioWindow(file, {
      startSeconds,
      endSeconds,
      targetSampleRate,
      signal,
    });
  }

  try {
    const response = await runDisposableExtractWorker(
      {
        type: 'extract-window',
        file,
        startSeconds,
        endSeconds,
        targetSampleRate,
      },
      signal,
    );

    if (response.type === 'no-audio') {
      throw new NoAudioTrackError();
    }
    if (response.type === 'window-result') {
      return response.samples;
    }
    throw new Error(
      response.type === 'error'
        ? response.message
        : 'Не вдалося витягти фрагмент аудіо з медіафайлу.',
    );
  } catch (error) {
    if (error instanceof NoAudioTrackError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    if (allowPacketSliceFallback) {
      return extractPacketSlicedAudioWindow(file, {
        startSeconds,
        endSeconds,
        targetSampleRate,
        signal,
      });
    }
    throw error;
  }
}

/**
 * Fallback full-file extraction used ONLY when the browser lacks WebCodecs AudioDecoder
 * for the video's audio codec: first attempts audio-only MP4 remux inside a disposable Worker
 * (dropping video frames), then falls back to native AudioContext.decodeAudioData().
 */
export async function extractFullVideoAudioFallback(
  file: File,
  targetSampleRate: number,
  options: { signal?: AbortSignal } = {},
): Promise<Float32Array> {
  const { signal } = options;
  throwIfAborted(signal);

  try {
    const remux = await runDisposableExtractWorker({ type: 'remux-audio', file }, signal);
    if (remux.type === 'no-audio') {
      throw new NoAudioTrackError();
    }
    if (remux.type === 'remux-result') {
      throwIfAborted(signal);
      const samples = await decodeAndResampleArrayBuffer(remux.buffer, targetSampleRate);
      if (samples.length > 0) return samples;
    }
  } catch (error) {
    if (error instanceof NoAudioTrackError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
  }

  try {
    throwIfAborted(signal);
    const samples = await decodeAndResampleAudio(file, targetSampleRate);
    throwIfAborted(signal);
    if (samples.length === 0) {
      throw new NoAudioTrackError();
    }
    return samples;
  } catch (error) {
    if (error instanceof NoAudioTrackError) throw error;
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new Error('Не вдалося витягти аудіо з цього відеофайлу. Спробуйте формат MP4, MOV або WebM.');
  }
}
