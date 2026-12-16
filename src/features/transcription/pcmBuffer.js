/**
 * Chunked mono PCM accumulator for microphone recording and live utterances.
 * Keeps audio as small Float32Array chunks until flattened or released.
 */
export function createPcmBuffer(sampleRate = 16_000) {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('Sample rate must be a positive number.');
  }

  let chunks = [];
  let sampleCount = 0;

  return {
    append(chunk) {
      if (!(chunk instanceof Float32Array) || chunk.length === 0) return sampleCount;
      chunks.push(chunk.slice());
      sampleCount += chunk.length;
      return sampleCount;
    },
    getSampleCount() {
      return sampleCount;
    },
    getDurationSeconds() {
      return sampleCount / sampleRate;
    },
    toFloat32Array() {
      const merged = new Float32Array(sampleCount);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }
      return merged;
    },
    clear() {
      chunks = [];
      sampleCount = 0;
    },
  };
}

/** Computes scalar RMS amplitude for a Float32 PCM frame. */
export function computeAudioRms(samples) {
  if (!(samples instanceof Float32Array) || samples.length === 0) return 0;
  let sumSquares = 0;
  for (let index = 0; index < samples.length; index++) {
    const value = samples[index];
    sumSquares += value * value;
  }
  return Math.sqrt(sumSquares / samples.length);
}

/** Linear mono resampler used as a ScriptProcessor fallback when AudioWorklet is unavailable. */
export function resampleLinear(samples, fromRate, toRate) {
  if (!Number.isFinite(fromRate) || fromRate <= 0 || !Number.isFinite(toRate) || toRate <= 0) {
    throw new RangeError('Sample rates must be positive numbers.');
  }
  if (!(samples instanceof Float32Array) || samples.length === 0) {
    return new Float32Array(0);
  }
  if (fromRate === toRate) {
    return samples.slice();
  }

  const ratio = fromRate / toRate;
  const outputLength = Math.max(1, Math.round(samples.length / ratio));
  const output = new Float32Array(outputLength);

  for (let index = 0; index < outputLength; index++) {
    const sourcePosition = index * ratio;
    const leftIndex = Math.floor(sourcePosition);
    const rightIndex = Math.min(leftIndex + 1, samples.length - 1);
    const fraction = sourcePosition - leftIndex;
    output[index] = samples[leftIndex] * (1 - fraction) + samples[rightIndex] * fraction;
  }

  return output;
}

/**
 * Anti-aliased windowed-sinc (Lanczos) mono resampler.
 * Applies a low-pass cutoff at the target Nyquist frequency when downsampling
 * (e.g. 48 kHz -> 16 kHz) so high-frequency consonants do not fold back as aliasing noise.
 */
export function resampleSinc(samples, fromRate, toRate, lobes = 4) {
  if (!Number.isFinite(fromRate) || fromRate <= 0 || !Number.isFinite(toRate) || toRate <= 0) {
    throw new RangeError('Sample rates must be positive numbers.');
  }
  if (!(samples instanceof Float32Array) || samples.length === 0) {
    return new Float32Array(0);
  }
  if (fromRate === toRate) {
    return samples.slice();
  }

  const ratio = fromRate / toRate;
  const outputLength = Math.max(1, Math.round(samples.length / ratio));
  const output = new Float32Array(outputLength);
  const cutoff = toRate < fromRate ? toRate / fromRate : 1;
  const safeLobes = Math.max(2, Math.floor(lobes));
  const radius = Math.ceil(safeLobes / cutoff);
  const pi = Math.PI;

  for (let i = 0; i < outputLength; i += 1) {
    const center = i * ratio;
    const left = Math.max(0, Math.floor(center) - radius);
    const right = Math.min(samples.length - 1, Math.ceil(center) + radius);

    let sum = 0;
    let weightSum = 0;

    for (let j = left; j <= right; j += 1) {
      const dx = j - center;
      const u = dx * cutoff;
      const v = dx / radius;
      const sinc = Math.abs(u) < 1e-7 ? 1 : Math.sin(pi * u) / (pi * u);
      const lanczos = Math.abs(v) < 1e-7 ? 1 : Math.sin(pi * v) / (pi * v);
      const weight = sinc * lanczos;
      sum += samples[j] * weight;
      weightSum += weight;
    }

    output[i] = weightSum !== 0 ? sum / weightSum : 0;
  }

  return output;
}
