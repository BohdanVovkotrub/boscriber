export type SpeechRegion = {
  start: number;
  end: number;
  sourceSegmentIndex: number;
  boundary?: string;
  audio?: Float32Array;
  language?: string;
  sourceSegmentIndexes?: number[];
  boundaries?: string[];
};

export function normalizeVadSpeechRegions(
  vadSegments: Array<{ start: number; end: number; audio?: Float32Array }>,
  vadSampleRate?: number,
): Array<{ start: number; end: number; audio?: Float32Array }>;

export function splitLongSpeechRegions(
  vadSegments: Array<{ start: number; end: number }>,
  speechScores: number[],
  options?: { maxSeconds?: number; minCutSeconds?: number; frameSeconds?: number },
): SpeechRegion[];

export function mergeSpeechRegions(
  regions: SpeechRegion[],
  samples: Float32Array,
  sampleRate: number,
  maxSeconds?: number,
  options?: { languageAware?: boolean },
): Array<SpeechRegion & { audio: Float32Array }>;
