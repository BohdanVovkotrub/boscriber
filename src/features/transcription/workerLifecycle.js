/**
 * Controlled Worker disposal protocol for heavy ONNX Web Workers.
 *
 * Important iOS Safari reality: neither `Worker.terminate()` nor timers/rAF provide
 * a browser guarantee that OS-level RAM has been physically reclaimed. Instead, this
 * protocol enforces deterministic resource cleanup BEFORE releasing the worker reference:
 *   1. Main thread sends `{ type: 'dispose' }`.
 *   2. Worker finishes any in-flight step, calls `await session.release()`, nulls references,
 *      replies `{ type: 'disposed' }`, and calls `self.close()`.
 *   3. Main thread waits for `{ type: 'disposed' }` and only uses `worker.terminate()`
 *      as an emergency fallback when the timeout expires or the worker errored.
 */
export const DEFAULT_WORKER_DISPOSE_TIMEOUT_MS = 4000;

export function disposeWorkerGracefully(
  worker,
  {
    timeoutMs = DEFAULT_WORKER_DISPOSE_TIMEOUT_MS,
    disposeMessage = { type: 'dispose' },
    isDisposedMessage = (data) => Boolean(data && data.type === 'disposed'),
  } = {},
) {
  if (!worker) {
    return Promise.resolve({ graceful: true, forcedTerminate: false, timedOut: false });
  }

  return new Promise((resolve) => {
    let settled = false;
    let timer = null;

    const finish = (outcome) => {
      if (settled) return;
      settled = true;
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      worker.removeEventListener?.('message', onMessage);
      worker.removeEventListener?.('error', onError);
      if (outcome.forcedTerminate) {
        try {
          worker.terminate?.();
        } catch {
          // Ignore terminate errors on already-closed workers.
        }
      }
      resolve(outcome);
    };

    const onMessage = (event) => {
      if (isDisposedMessage(event?.data)) {
        finish({ graceful: true, forcedTerminate: false, timedOut: false });
      }
    };

    const onError = () => {
      finish({ graceful: false, forcedTerminate: true, timedOut: false });
    };

    worker.addEventListener?.('message', onMessage);
    worker.addEventListener?.('error', onError);

    const safeTimeout = Number.isFinite(timeoutMs) && timeoutMs > 0
      ? timeoutMs
      : DEFAULT_WORKER_DISPOSE_TIMEOUT_MS;
    timer = setTimeout(() => {
      finish({ graceful: false, forcedTerminate: true, timedOut: true });
    }, safeTimeout);

    try {
      worker.postMessage(disposeMessage);
    } catch {
      finish({ graceful: false, forcedTerminate: true, timedOut: false });
    }
  });
}

/**
 * Worker-side helper for executing deterministic disposal before self.close().
 * Ensures `release()` completes, notifies the parent with `{ type: 'disposed' }`,
 * and then closes the worker scope cleanly.
 */
export async function completeWorkerSelfDispose({
  release,
  postMessage,
  closeWorker,
} = {}) {
  try {
    if (typeof release === 'function') {
      await release();
    }
  } finally {
    try {
      postMessage?.({ type: 'disposed' });
    } finally {
      try {
        closeWorker?.();
      } catch {
        // Ignore close errors in non-worker test environments.
      }
    }
  }
}
