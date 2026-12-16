export interface AudioSegmentDiagnostic {
  number: number;
  durationSeconds: number;
  rms: number;
  boundaries?: string[];
  language?: string;
}

export function summarizeAudioSegments(
  segments: Array<Float32Array | { audio: Float32Array }>,
  sampleRate: number,
): AudioSegmentDiagnostic[];
