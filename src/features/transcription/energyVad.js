import { computeAudioRms, createPcmBuffer } from './pcmBuffer.js';

export const DEFAULT_ENERGY_VAD_OPTIONS = {
  sampleRate: 16_000,
  frameSamples: 1536,
  minRmsThreshold: 0.015,
  noiseMultiplier: 2.2,
  adaptationRate: 0.05,
  minZcr: 0.02,
  maxZcr: 0.45,
  speechAttackFrames: 2,
  preSpeechPadMs: 250,
  minSpeechMs: 300,
  redemptionMs: 700,
};

/** Computes Zero Crossing Rate in [0, 1] to reject low-frequency thumps and steady hum. */
export function computeZeroCrossingRate(samples) {
  if (!(samples instanceof Float32Array) || samples.length < 2) return 0;
  let crossings = 0;
  for (let index = 1; index < samples.length; index++) {
    const previous = samples[index - 1];
    const current = samples[index];
    if ((current >= 0 && previous < 0) || (current < 0 && previous >= 0)) {
      crossings += 1;
    }
  }
  return crossings / (samples.length - 1);
}

/**
 * Pure-JS adaptive RMS + ZCR Voice Activity Detector (0 MB ONNX/WASM).
 * Dynamically tracks room noise floor, filters non-speech thumps via ZCR,
 * preserves pre-speech padding, and emits speech-start / speech-end / misfire events.
 */
export function createAdaptiveEnergyVad(options = {}) {
  const settings = { ...DEFAULT_ENERGY_VAD_OPTIONS, ...options };
  validateEnergyVadSettings(settings);

  const frameDurationMs = (settings.frameSamples / settings.sampleRate) * 1000;
  const preSpeechPadFrames = Math.max(0, Math.round(settings.preSpeechPadMs / frameDurationMs));
  const ringCapacity = Math.max(preSpeechPadFrames, settings.speechAttackFrames);
  const redemptionFrames = Math.max(1, Math.round(settings.redemptionMs / frameDurationMs));
  const minSpeechSamples = Math.round((settings.minSpeechMs / 1000) * settings.sampleRate);

  const speechBuffer = createPcmBuffer(settings.sampleRate);
  let preSpeechRing = [];
  let noiseFloor = settings.minRmsThreshold * 0.6;
  let speaking = false;
  let attackCounter = 0;
  let silenceCounter = 0;
  let trailingSilenceSamples = 0;

  function pushPreSpeechFrame(frame) {
    preSpeechRing.push(frame.slice());
    if (preSpeechRing.length > ringCapacity) {
      preSpeechRing.shift();
    }
  }

  function finalizeSpeech(trimTrailingSilence) {
    const raw = speechBuffer.toFloat32Array();
    speechBuffer.clear();
    speaking = false;
    attackCounter = 0;
    silenceCounter = 0;
    const trimSamples = trimTrailingSilence ? Math.min(trailingSilenceSamples, raw.length) : 0;
    trailingSilenceSamples = 0;

    const trimmed = trimSamples > 0 ? raw.subarray(0, raw.length - trimSamples).slice() : raw;
    if (trimmed.length < minSpeechSamples) {
      return { type: 'misfire' };
    }
    return { type: 'speech-end', audio: trimmed };
  }

  return {
    processFrame(frame) {
      if (!(frame instanceof Float32Array) || frame.length === 0) {
        return { rms: 0, zcr: 0, threshold: settings.minRmsThreshold, isSpeechFrame: false, speaking, event: null };
      }

      const rms = computeAudioRms(frame);
      const zcr = computeZeroCrossingRate(frame);
      const threshold = Math.max(settings.minRmsThreshold, noiseFloor * settings.noiseMultiplier);
      const isSpeechFrame = rms >= threshold && zcr >= settings.minZcr && zcr <= settings.maxZcr;

      let event = null;

      if (!speaking) {
        if (isSpeechFrame) {
          attackCounter += 1;
          pushPreSpeechFrame(frame);
          if (attackCounter >= settings.speechAttackFrames) {
            speaking = true;
            silenceCounter = 0;
            trailingSilenceSamples = 0;
            for (const paddedFrame of preSpeechRing) {
              speechBuffer.append(paddedFrame);
            }
            preSpeechRing = [];
            event = { type: 'speech-start' };
          }
        } else {
          attackCounter = 0;
          if (rms < threshold) {
            noiseFloor = noiseFloor * (1 - settings.adaptationRate) + rms * settings.adaptationRate;
          }
          pushPreSpeechFrame(frame);
        }
      } else {
        speechBuffer.append(frame);
        if (isSpeechFrame) {
          silenceCounter = 0;
          trailingSilenceSamples = 0;
        } else {
          silenceCounter += 1;
          trailingSilenceSamples += frame.length;
          if (rms < threshold) {
            noiseFloor = noiseFloor * (1 - settings.adaptationRate * 0.25) + rms * (settings.adaptationRate * 0.25);
          }
          if (silenceCounter >= redemptionFrames) {
            event = finalizeSpeech(true);
          }
        }
      }

      return { rms, zcr, threshold, isSpeechFrame, speaking, event };
    },

    flush() {
      if (!speaking) {
        preSpeechRing = [];
        attackCounter = 0;
        return null;
      }
      return finalizeSpeech(false);
    },

    reset() {
      speechBuffer.clear();
      preSpeechRing = [];
      speaking = false;
      attackCounter = 0;
      silenceCounter = 0;
      trailingSilenceSamples = 0;
    },

    getNoiseFloor() {
      return noiseFloor;
    },
  };
}

function validateEnergyVadSettings(settings) {
  if (
    !Number.isFinite(settings.sampleRate) || settings.sampleRate <= 0 ||
    !Number.isFinite(settings.frameSamples) || settings.frameSamples <= 0 ||
    !Number.isFinite(settings.minRmsThreshold) || settings.minRmsThreshold <= 0 ||
    !Number.isFinite(settings.noiseMultiplier) || settings.noiseMultiplier < 1 ||
    !Number.isFinite(settings.adaptationRate) || settings.adaptationRate <= 0 || settings.adaptationRate > 1 ||
    !Number.isInteger(settings.speechAttackFrames) || settings.speechAttackFrames < 1
  ) {
    throw new RangeError('Invalid adaptive energy VAD configuration.');
  }
}
