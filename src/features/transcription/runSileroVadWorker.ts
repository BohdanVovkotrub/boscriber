import type { PrecomputedVadResult, VadWorkerRequest, VadWorkerResponse } from './vad.worker';

export type { PrecomputedVadResult };

/**
 * Runs Silero NonRealTimeVAD inside a disposable Web Worker and terminates it
 * immediately after receiving timestamps & scores, so iOS WebKit frees 100% of
 * Silero's ONNX Runtime Emscripten WASM linear memory before Whisper loads.
 */
export function runSileroVadInDisposableWorker(
  samples: Float32Array,
  sampleRate: number,
  options: { signal?: AbortSignal } = {},
): Promise<PrecomputedVadResult> {
  const { signal } = options;
  if (signal?.aborted) {
    return Promise.reject(new DOMException('Операцію скасовано.', 'AbortError'));
  }

  return new Promise<PrecomputedVadResult>((resolve, reject) => {
    const worker = new Worker(new URL('./vad.worker.ts', import.meta.url), {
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

    worker.onmessage = (event: MessageEvent<VadWorkerResponse>) => {
      const response = event.data;
      cleanup();
      if (response.type === 'vad-result') {
        resolve(response.result);
      } else {
        reject(new Error(response.message));
      }
    };

    worker.onerror = (event) => {
      cleanup();
      reject(new Error(event.message || 'Помилка у фоновому потоці Silero VAD.'));
    };

    // Transfer a temporary copy to the disposable VAD worker (freed immediately on terminate())
    const vadSamples = samples.slice();
    const request: VadWorkerRequest = {
      type: 'run-vad',
      samples: vadSamples,
      sampleRate,
    };
    worker.postMessage(request, [vadSamples.buffer]);
  });
}
