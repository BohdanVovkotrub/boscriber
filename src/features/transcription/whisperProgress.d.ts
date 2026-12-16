export function estimateWhisperChunkCount(
  sampleCount: number,
  sampleRate: number,
  chunkLengthSeconds: number,
  strideLengthSeconds: number,
): number;

export function createWhisperProgressReporter(
  totalChunks: number,
  onProgress: (progress: number) => void,
  expectedTokensPerChunk?: number,
): {
  createStreamer: () => { put: (batch: bigint[][]) => void; end: () => void };
  completeChunk: () => void;
};
