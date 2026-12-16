/**
 * Mixes multi-channel AudioBuffer-like PCM channels into a single mono Float32Array.
 */
export function mixChannelsToMono(channels) {
  if (!Array.isArray(channels) || channels.length === 0) {
    return new Float32Array(0);
  }
  const first = channels[0];
  if (!(first instanceof Float32Array) || first.length === 0) {
    return new Float32Array(0);
  }
  if (channels.length === 1) {
    return first.slice();
  }

  const length = first.length;
  const mono = new Float32Array(length);
  const scale = 1 / channels.length;

  for (let ch = 0; ch < channels.length; ch += 1) {
    const channelData = channels[ch];
    if (!(channelData instanceof Float32Array)) continue;
    const limit = Math.min(length, channelData.length);
    for (let i = 0; i < limit; i += 1) {
      mono[i] += channelData[i] * scale;
    }
  }
  return mono;
}

/**
 * Encodes 16-bit PCM mono WAV bytes from a Float32Array so extracted video audio
 * can be played back reliably in standard <audio> preview controls across all browsers.
 */
export function encodeMonoWavBytes(samples, sampleRate = 16_000) {
  const safeRate = Number.isFinite(sampleRate) && sampleRate > 0 ? Math.round(sampleRate) : 16_000;
  const count = samples instanceof Float32Array ? samples.length : 0;
  const dataByteLength = count * 2;
  const buffer = new ArrayBuffer(44 + dataByteLength);
  const view = new DataView(buffer);

  const writeAscii = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataByteLength, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, safeRate, true);
  view.setUint32(28, safeRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(36, 'data');
  view.setUint32(40, dataByteLength, true);

  let offset = 44;
  for (let i = 0; i < count; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff), true);
    offset += 2;
  }

  return new Uint8Array(buffer);
}
