export function readAudioDuration(file: File): Promise<number> {
  return new Promise((resolve, reject) => {
    const audio = document.createElement('audio');
    const objectUrl = URL.createObjectURL(file);

    const cleanup = () => {
      URL.revokeObjectURL(objectUrl);
      audio.removeAttribute('src');
      audio.load();
    };

    audio.preload = 'metadata';
    audio.onloadedmetadata = () => {
      const duration = audio.duration;
      cleanup();
      if (!Number.isFinite(duration)) {
        reject(new Error('Не вдалося визначити тривалість аудіофайлу.'));
        return;
      }
      resolve(duration);
    };
    audio.onerror = () => {
      cleanup();
      reject(new Error('Браузер не зміг прочитати метадані цього аудіофайлу.'));
    };
    audio.src = objectUrl;
  });
}

export async function decodeAndResampleArrayBuffer(
  encodedAudio: ArrayBuffer,
  sampleRate: number,
): Promise<Float32Array> {
  const context = new AudioContext();

  try {
    const decodedAudio = await context.decodeAudioData(encodedAudio.slice(0));
    const frameCount = Math.max(1, Math.ceil(decodedAudio.duration * sampleRate));
    const offlineContext = new OfflineAudioContext(1, frameCount, sampleRate);
    const source = offlineContext.createBufferSource();

    source.buffer = decodedAudio;
    source.connect(offlineContext.destination);
    source.start();

    const resampledAudio = await offlineContext.startRendering();
    return resampledAudio.getChannelData(0).slice();
  } finally {
    await context.close();
  }
}

export async function decodeAndResampleAudio(file: File, sampleRate: number): Promise<Float32Array> {
  const encodedAudio = await file.arrayBuffer();
  return decodeAndResampleArrayBuffer(encodedAudio, sampleRate);
}
