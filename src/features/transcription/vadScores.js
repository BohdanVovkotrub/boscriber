/** Collects Silero's per-frame speech scores through the existing VAD pass. */
export async function runVadWithScores(vad, samples, sampleRate) {
  const speechScores = [];
  const originalProcess = vad.frameProcessor.process;
  vad.frameProcessor.process = async (frame, handleEvent) => {
    await originalProcess.call(vad.frameProcessor, frame, (event) => {
      if ('probs' in event && Number.isFinite(event.probs.isSpeech)) {
        speechScores.push(event.probs.isSpeech);
      }
      handleEvent(event);
    });
  };

  const speechSegments = [];
  try {
    for await (const segment of vad.run(samples, sampleRate)) speechSegments.push(segment);
  } finally {
    vad.frameProcessor.process = originalProcess;
  }

  return { speechSegments, speechScores };
}
