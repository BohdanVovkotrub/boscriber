/**
 * Estimate how many overlapping audio windows the Transformers.js ASR pipeline creates.
 *
 * @param {number} sampleCount
 * @param {number} sampleRate
 * @param {number} chunkLengthSeconds
 * @param {number} strideLengthSeconds
 */
export function estimateWhisperChunkCount(sampleCount, sampleRate, chunkLengthSeconds, strideLengthSeconds) {
  if (
    !Number.isFinite(sampleCount) || sampleCount < 0 ||
    !Number.isFinite(sampleRate) || sampleRate <= 0 ||
    !Number.isFinite(chunkLengthSeconds) || chunkLengthSeconds <= 0 ||
    !Number.isFinite(strideLengthSeconds) || strideLengthSeconds < 0 ||
    strideLengthSeconds * 2 >= chunkLengthSeconds
  ) {
    throw new Error('Некоректні параметри аудіофрагментів.');
  }

  const windowSize = sampleRate * chunkLengthSeconds;
  if (sampleCount <= windowSize) return 1;

  const stepSize = windowSize - sampleRate * strideLengthSeconds * 2;
  return Math.ceil((sampleCount - windowSize) / stepSize) + 1;
}

/**
 * Reports inference progress from generated Whisper tokens and completed audio chunks.
 *
 * @param {number} totalChunks
 * @param {(progress: number) => void} onProgress
 * @param {number} [expectedTokensPerChunk=128]
 */
export function createWhisperProgressReporter(totalChunks, onProgress, expectedTokensPerChunk = 128) {
  if (!Number.isInteger(totalChunks) || totalChunks < 1 || expectedTokensPerChunk < 1) {
    throw new Error('Некоректні параметри відстеження прогресу.');
  }

  let completedChunks = 0;
  let lastProgress = -1;

  function report(tokenCount = 0) {
    const chunkProgress = Math.min(tokenCount / expectedTokensPerChunk, 0.95);
    const progress = Math.min(99, Math.max(1, Math.floor(((completedChunks + chunkProgress) / totalChunks) * 100)));
    if (progress !== lastProgress) {
      lastProgress = progress;
      onProgress(progress);
    }
  }

  return {
    createStreamer() {
      let isInitialPrompt = true;
      let generatedTokenCount = 0;

      return {
        put(batch) {
          if (isInitialPrompt) {
            isInitialPrompt = false;
            return;
          }

          generatedTokenCount += batch.reduce((count, tokens) => count + tokens.length, 0);
          report(generatedTokenCount);
        },
        end() {},
      };
    },
    completeChunk() {
      completedChunks = Math.min(completedChunks + 1, totalChunks);
      report();
    },
  };
}
