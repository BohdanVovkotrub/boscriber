/** Returns scalar-only diagnostics; audio samples are never retained in the result. */
export function summarizeAudioSegments(segments, sampleRate) {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('Sample rate must be a positive number.');
  }

  return segments.map((segment, index) => {
    const audio = segment instanceof Float32Array ? segment : segment.audio;
    let sumSquares = 0;
    for (const sample of audio) sumSquares += sample * sample;

    const metadata = segment instanceof Float32Array ? {} : segment;
    const boundaries = Array.isArray(metadata.boundaries)
      ? [...new Set(metadata.boundaries)]
      : metadata.boundary ? [metadata.boundary] : undefined;

    return {
      number: index + 1,
      durationSeconds: audio.length / sampleRate,
      rms: audio.length === 0 ? 0 : Math.sqrt(sumSquares / audio.length),
      ...(boundaries ? { boundaries } : {}),
      ...(metadata.language ? { language: metadata.language } : {}),
    };
  });
}
