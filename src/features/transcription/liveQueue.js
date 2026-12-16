/**
 * Sequential queue for live microphone transcription.
 * Finalized utterances are always processed in FIFO order; interim previews
 * run only when enabled (WebGPU) and the worker is completely idle, and stale
 * interim replies are discarded if their utterance has already finalized.
 */
export function createLiveTranscriptionQueue({
  runTask,
  onFinalResult = () => {},
  onInterimResult = () => {},
  onQueueChange = () => {},
  onError = () => {},
  interimEnabled = false,
}) {
  if (typeof runTask !== 'function') {
    throw new TypeError('runTask must be a function.');
  }

  let allowInterim = Boolean(interimEnabled);
  let activeTask = null;
  let finalQueue = [];
  let generation = 0;
  let finalizedUtterances = new Set();
  let idleResolvers = [];

  function pendingFinalCount() {
    const activeFinal = activeTask && !activeTask.isInterim ? 1 : 0;
    return finalQueue.length + activeFinal;
  }

  function notifyQueueState() {
    onQueueChange({
      pendingFinalCount: pendingFinalCount(),
      isBusy: activeTask !== null,
      isInterimRunning: Boolean(activeTask?.isInterim),
      interimEnabled: allowInterim,
    });
  }

  function resolveIdleIfDone() {
    if (activeTask === null && finalQueue.length === 0) {
      const resolvers = idleResolvers;
      idleResolvers = [];
      for (const resolve of resolvers) resolve();
    }
  }

  function pump() {
    if (activeTask !== null || finalQueue.length === 0) {
      notifyQueueState();
      resolveIdleIfDone();
      return;
    }

    const nextTask = finalQueue.shift();
    startTask(nextTask);
  }

  function startTask(task) {
    const taskGeneration = generation;
    activeTask = task;
    notifyQueueState();

    let taskPromise;
    try {
      taskPromise = Promise.resolve(runTask(task));
    } catch (error) {
      taskPromise = Promise.reject(error);
    }

    taskPromise
      .then((result) => {
        if (taskGeneration !== generation) return;
        if (task.isInterim) {
          if (!finalizedUtterances.has(task.utteranceId)) {
            onInterimResult(result, task);
          }
        } else {
          onFinalResult(result, task);
        }
      })
      .catch((error) => {
        if (taskGeneration !== generation) return;
        if (!task.isInterim) {
          onError(error, task);
        }
      })
      .finally(() => {
        if (taskGeneration !== generation) return;
        activeTask = null;
        pump();
      });
  }

  return {
    enqueueFinal(task) {
      finalizedUtterances.add(task.utteranceId);
      finalQueue.push({ ...task, isInterim: false });
      pump();
    },
    requestInterim(task) {
      if (!allowInterim) return false;
      if (activeTask !== null || finalQueue.length > 0) return false;
      if (finalizedUtterances.has(task.utteranceId)) return false;
      startTask({ ...task, isInterim: true });
      return true;
    },
    setInterimEnabled(enabled) {
      allowInterim = Boolean(enabled);
      notifyQueueState();
    },
    isInterimEnabled() {
      return allowInterim;
    },
    getPendingFinalCount() {
      return pendingFinalCount();
    },
    waitUntilIdle() {
      if (activeTask === null && finalQueue.length === 0) {
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        idleResolvers.push(resolve);
      });
    },
    cancel() {
      generation += 1;
      activeTask = null;
      finalQueue = [];
      finalizedUtterances = new Set();
      notifyQueueState();
      resolveIdleIfDone();
    },
  };
}
