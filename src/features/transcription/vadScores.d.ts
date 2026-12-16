export function runVadWithScores(
  vad: {
    frameProcessor: {
      process: (frame: Float32Array, handleEvent: (event: unknown) => void) => Promise<void>;
    };
    run: (samples: Float32Array, sampleRate: number) => AsyncGenerator<{
      audio: Float32Array;
      start: number;
      end: number;
    }>;
  },
  samples: Float32Array,
  sampleRate: number,
): Promise<{
  speechSegments: Array<{ audio: Float32Array; start: number; end: number }>;
  speechScores: number[];
}>;
