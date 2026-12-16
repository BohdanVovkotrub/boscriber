import type { MicVAD } from '@ricky0123/vad-web';
import type { LiveVadEngine, LiveVadPreference } from '../device/deviceProfile';
import {
  createAdaptiveEnergyVad,
  DEFAULT_ENERGY_VAD_OPTIONS,
  type EnergyVadOptions,
} from './energyVad.js';
import { computeAudioRms, createPcmBuffer, resampleLinear } from './pcmBuffer.js';
import { mapMicrophoneError } from './microphoneError.js';

export interface MicrophoneConfig {
  liveMaxUtteranceSeconds: number;
  liveInterimIntervalMs: number;
  liveInterimMinSeconds: number;
  vadRedemptionMs: number;
  vadMinSpeechMs: number;
  vadPreSpeechPadMs: number;
  maxRecordingSeconds: number;
  energyVad?: Partial<EnergyVadOptions>;
}

export const DEFAULT_MICROPHONE_CONFIG: MicrophoneConfig = {
  liveMaxUtteranceSeconds: 25,
  liveInterimIntervalMs: 1500,
  liveInterimMinSeconds: 1.2,
  vadRedemptionMs: 700,
  vadMinSpeechMs: 300,
  vadPreSpeechPadMs: 250,
  maxRecordingSeconds: 1800,
  energyVad: { ...DEFAULT_ENERGY_VAD_OPTIONS },
};

export interface RecCaptureHandle {
  stop: () => Promise<{ samples: Float32Array; durationSeconds: number }>;
}

export interface LiveCaptureHandle {
  activeVadEngine: LiveVadEngine;
  stop: () => Promise<void>;
}

export interface LiveUtterancePayload {
  utteranceId: number;
  startSeconds: number;
  endSeconds: number;
  audio: Float32Array;
}

const WORKLET_FRAME_SAMPLES = 1536;
const VAD_ASSET_BASE_PATH = `${import.meta.env.BASE_URL}vendor/vad/`;

function assertMicrophoneSupport() {
  const secure = typeof window !== 'undefined' ? window.isSecureContext : false;
  const hasMediaDevices = typeof navigator !== 'undefined' && Boolean(navigator.mediaDevices?.getUserMedia);
  if (!secure || !hasMediaDevices) {
    throw new Error(mapMicrophoneError(null, { isSecureContext: secure, hasMediaDevices }));
  }
}

async function requestMicrophoneStream(): Promise<MediaStream> {
  try {
    return await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (error) {
    throw new Error(mapMicrophoneError(error, {
      isSecureContext: window.isSecureContext,
      hasMediaDevices: Boolean(navigator.mediaDevices?.getUserMedia),
    }));
  }
}

function stopMediaStream(stream: MediaStream | null) {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

function isVadMemoryOrWasmError(error: unknown) {
  const message = error instanceof Error ? error.message : String(error ?? '');
  return /(out of memory|initwasm|no available backend|wasm|memory)/i.test(message);
}

async function attachFramePipeline(
  audioContext: AudioContext,
  stream: MediaStream,
  sampleRate: number,
  onFrame: (frame: Float32Array) => void,
) {
  const sourceNode = audioContext.createMediaStreamSource(stream);
  const muteGainNode = audioContext.createGain();
  muteGainNode.gain.value = 0;

  let processorNode: AudioNode;
  if ('audioWorklet' in audioContext && typeof AudioWorkletNode === 'function' && sampleRate === 16_000) {
    await audioContext.audioWorklet.addModule(`${VAD_ASSET_BASE_PATH}vad.worklet.bundle.min.js`);
    const workletNode = new AudioWorkletNode(audioContext, 'vad-helper-worklet', {
      processorOptions: { frameSamples: WORKLET_FRAME_SAMPLES },
    });
    workletNode.port.onmessage = (event: MessageEvent<{ message?: string; data?: ArrayBuffer }>) => {
      if (event.data?.message === 'AUDIO_FRAME' && event.data.data instanceof ArrayBuffer) {
        onFrame(new Float32Array(event.data.data));
      }
    };
    sourceNode.connect(workletNode);
    workletNode.connect(muteGainNode);
    muteGainNode.connect(audioContext.destination);
    processorNode = workletNode;
  } else {
    const scriptNode = audioContext.createScriptProcessor(4096, 1, 1);
    scriptNode.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0);
      const resampled = resampleLinear(input, audioContext.sampleRate, sampleRate);
      onFrame(resampled);
    };
    sourceNode.connect(scriptNode);
    scriptNode.connect(muteGainNode);
    muteGainNode.connect(audioContext.destination);
    processorNode = scriptNode;
  }

  return () => {
    if ('port' in processorNode && processorNode.port) {
      try {
        (processorNode as AudioWorkletNode).port.postMessage('SPEECH_STOP');
        (processorNode as AudioWorkletNode).port.onmessage = null;
      } catch {
        // Ignore worklet port shutdown errors.
      }
    }
    if ('onaudioprocess' in processorNode) {
      (processorNode as ScriptProcessorNode).onaudioprocess = null;
    }
    for (const node of [processorNode, sourceNode, muteGainNode]) {
      try {
        node.disconnect();
      } catch {
        // Ignore disconnect errors.
      }
    }
  };
}

export async function startRecCapture(options: {
  sampleRate: number;
  maxRecordingSeconds: number;
  onLevel: (level: number) => void;
  onTick: (elapsedSeconds: number) => void;
  onInterrupted: (result: { samples: Float32Array; durationSeconds: number; reason: string }) => void;
}): Promise<RecCaptureHandle> {
  assertMicrophoneSupport();

  // Create AudioContext synchronously during user gesture for iOS Safari compatibility.
  const audioContext = new AudioContext();
  let stream: MediaStream | null = null;
  let disconnectPipeline: (() => void) | null = null;
  const pcmBuffer = createPcmBuffer(options.sampleRate);
  let stopped = false;
  let tickTimer: number | null = null;
  const startedAt = performance.now();

  const cleanupResources = async () => {
    if (tickTimer !== null) {
      window.clearInterval(tickTimer);
      tickTimer = null;
    }
    document.removeEventListener('visibilitychange', handleVisibilityChange);
    audioContext.onstatechange = null;

    if (disconnectPipeline) {
      disconnectPipeline();
      disconnectPipeline = null;
    }
    stopMediaStream(stream);
    stream = null;
    if (audioContext.state !== 'closed') {
      await audioContext.close().catch(() => {});
    }
  };

  const finalizeWithInterruption = async (reason: string) => {
    if (stopped) return;
    stopped = true;
    await cleanupResources();
    const samples = pcmBuffer.toFloat32Array();
    const durationSeconds = pcmBuffer.getDurationSeconds();
    pcmBuffer.clear();
    options.onInterrupted({ samples, durationSeconds, reason });
  };

  const handleVisibilityChange = () => {
    if (document.visibilityState === 'hidden') {
      void finalizeWithInterruption('Запис зупинено через згортання вкладки. Записаний фрагмент збережено.');
    }
  };

  const handleFrame = (frame16k: Float32Array) => {
    if (stopped) return;
    pcmBuffer.append(frame16k);
    options.onLevel(Math.min(1, computeAudioRms(frame16k) * 5));
    if (pcmBuffer.getDurationSeconds() >= options.maxRecordingSeconds) {
      void finalizeWithInterruption(
        `Досягнуто ліміт тривалості запису (${Math.round(options.maxRecordingSeconds / 60)} хв). Запис завершено.`,
      );
    }
  };

  try {
    stream = await requestMicrophoneStream();
    if (audioContext.state === 'suspended') {
      await audioContext.resume();
    }

    const [audioTrack] = stream.getAudioTracks();
    if (audioTrack) {
      audioTrack.onended = () => {
        void finalizeWithInterruption('Запис перервано системою або відключенням мікрофона.');
      };
    }

    audioContext.onstatechange = () => {
      if ((audioContext.state as string) === 'interrupted') {
        void finalizeWithInterruption('Аудіосесію перервано системою (можливо, дзвінок або інший застосунок).');
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);

    disconnectPipeline = await attachFramePipeline(audioContext, stream, options.sampleRate, handleFrame);

    tickTimer = window.setInterval(() => {
      if (!stopped) {
        options.onTick((performance.now() - startedAt) / 1000);
      }
    }, 250);
  } catch (error) {
    stopped = true;
    await cleanupResources();
    pcmBuffer.clear();
    throw error;
  }

  return {
    async stop() {
      if (stopped) {
        return { samples: new Float32Array(0), durationSeconds: 0 };
      }
      stopped = true;
      await cleanupResources();
      const samples = pcmBuffer.toFloat32Array();
      const durationSeconds = pcmBuffer.getDurationSeconds();
      pcmBuffer.clear();
      return { samples, durationSeconds };
    },
  };
}

export async function startLiveCapture(options: {
  sampleRate: number;
  config: MicrophoneConfig;
  vadPreference: LiveVadPreference;
  defaultLiveVadEngine: LiveVadEngine;
  isInterimEnabled: () => boolean;
  onSpeechState: (speaking: boolean) => void;
  onLevel: (level: number) => void;
  onTick: (elapsedSeconds: number) => void;
  onUtteranceFinal: (payload: LiveUtterancePayload) => void;
  onUtteranceInterim: (payload: LiveUtterancePayload) => void;
  onUtteranceDiscard: (utteranceId: number) => void;
  onVadFallback?: (reason: string) => void;
  onInterrupted: (reason: string) => void;
}): Promise<LiveCaptureHandle> {
  assertMicrophoneSupport();

  const audioContext = new AudioContext();
  let stream: MediaStream | null = null;
  let vad: MicVAD | null = null;
  let disconnectEnergyPipeline: (() => void) | null = null;
  let flushEnergyVad: (() => void) | null = null;
  let stopped = false;
  let tickTimer: number | null = null;
  const startedAt = performance.now();

  const activeBuffer = createPcmBuffer(options.sampleRate);
  let speaking = false;
  let utteranceId = 0;
  let utteranceStartSeconds = 0;
  let forcedSplitCount = 0;
  let lastInterimAt = 0;
  let activeVadEngine: LiveVadEngine =
    options.vadPreference === 'auto' ? options.defaultLiveVadEngine : options.vadPreference;

  const elapsedSeconds = () => Math.max(0, (performance.now() - startedAt) / 1000);
  const minDurationSeconds = options.config.vadMinSpeechMs / 1000;

  const handleSpeechFrameBookkeeping = (frame: Float32Array) => {
    if (!speaking) return;
    activeBuffer.append(frame);
    const currentDuration = activeBuffer.getDurationSeconds();
    const nowSeconds = elapsedSeconds();

    // Enforce a hard max duration so continuous non-stop speech stays safely inside Whisper's 30s window.
    if (currentDuration >= options.config.liveMaxUtteranceSeconds) {
      const chunkAudio = activeBuffer.toFloat32Array();
      const completedId = utteranceId;
      const chunkStart = utteranceStartSeconds;
      activeBuffer.clear();
      forcedSplitCount += 1;
      utteranceId += 1;
      utteranceStartSeconds = nowSeconds;
      lastInterimAt = performance.now();
      options.onUtteranceFinal({
        utteranceId: completedId,
        startSeconds: chunkStart,
        endSeconds: nowSeconds,
        audio: chunkAudio,
      });
      return;
    }

    // Variant L2: emit interim snapshot on WebGPU while speaking.
    const nowMs = performance.now();
    if (
      options.isInterimEnabled() &&
      currentDuration >= options.config.liveInterimMinSeconds &&
      nowMs - lastInterimAt >= options.config.liveInterimIntervalMs
    ) {
      lastInterimAt = nowMs;
      options.onUtteranceInterim({
        utteranceId,
        startSeconds: utteranceStartSeconds,
        endSeconds: nowSeconds,
        audio: activeBuffer.toFloat32Array(),
      });
    }
  };

  const emitCompletedSpeech = (audio: Float32Array) => {
    speaking = false;
    options.onSpeechState(false);
    const nowSeconds = elapsedSeconds();
    const finalAudio = forcedSplitCount > 0 ? activeBuffer.toFloat32Array() : audio.slice();
    const completedId = utteranceId;
    const start = utteranceStartSeconds;
    activeBuffer.clear();
    forcedSplitCount = 0;

    if (finalAudio.length === 0 || finalAudio.length / options.sampleRate < minDurationSeconds) {
      options.onUtteranceDiscard(completedId);
      return;
    }

    options.onUtteranceFinal({
      utteranceId: completedId,
      startSeconds: start,
      endSeconds: nowSeconds,
      audio: finalAudio,
    });
  };

  const cleanupResources = async (flushActiveSpeech: boolean) => {
    if (tickTimer !== null) {
      window.clearInterval(tickTimer);
      tickTimer = null;
    }
    document.removeEventListener('visibilitychange', handleVisibilityChange);
    audioContext.onstatechange = null;

    if (flushActiveSpeech && flushEnergyVad) {
      flushEnergyVad();
    }
    flushEnergyVad = null;

    if (disconnectEnergyPipeline) {
      disconnectEnergyPipeline();
      disconnectEnergyPipeline = null;
    }

    if (vad) {
      if (flushActiveSpeech) {
        await vad.pause().catch(() => {});
      }
      await vad.destroy().catch(() => {});
      vad = null;
    }
    stopMediaStream(stream);
    stream = null;
    if (audioContext.state !== 'closed') {
      await audioContext.close().catch(() => {});
    }
    activeBuffer.clear();
  };

  const interruptLive = async (reason: string) => {
    if (stopped) return;
    stopped = true;
    speaking = false;
    options.onSpeechState(false);
    await cleanupResources(true);
    options.onInterrupted(reason);
  };

  const handleVisibilityChange = () => {
    if (document.visibilityState === 'hidden') {
      void interruptLive('Live-розпізнавання зупинено через згортання вкладки.');
    }
  };

  const startEnergyEngine = async (activeStream: MediaStream) => {
    activeVadEngine = 'energy';
    const energyVad = createAdaptiveEnergyVad({
      ...(options.config.energyVad ?? {}),
      sampleRate: options.sampleRate,
      frameSamples: WORKLET_FRAME_SAMPLES,
      preSpeechPadMs: options.config.vadPreSpeechPadMs,
      minSpeechMs: options.config.vadMinSpeechMs,
      redemptionMs: options.config.vadRedemptionMs,
    });

    flushEnergyVad = () => {
      const event = energyVad.flush();
      if (event?.type === 'speech-end') {
        emitCompletedSpeech(event.audio);
      } else if (event?.type === 'misfire') {
        speaking = false;
        activeBuffer.clear();
        options.onSpeechState(false);
        options.onUtteranceDiscard(utteranceId);
      }
    };

    disconnectEnergyPipeline = await attachFramePipeline(audioContext, activeStream, options.sampleRate, (frame) => {
      if (stopped) return;
      const frameResult = energyVad.processFrame(frame);
      options.onLevel(Math.min(1, frameResult.rms * 5));

      if (frameResult.event?.type === 'speech-start') {
        speaking = true;
        utteranceId += 1;
        utteranceStartSeconds = elapsedSeconds();
        forcedSplitCount = 0;
        lastInterimAt = performance.now();
        activeBuffer.clear();
        activeBuffer.append(frame);
        options.onSpeechState(true);
        return;
      }

      if (frameResult.event?.type === 'misfire') {
        speaking = false;
        activeBuffer.clear();
        options.onSpeechState(false);
        options.onUtteranceDiscard(utteranceId);
        return;
      }

      if (frameResult.event?.type === 'speech-end') {
        emitCompletedSpeech(frameResult.event.audio);
        return;
      }

      handleSpeechFrameBookkeeping(frame);
    });
  };

  const startSileroEngine = async (activeStream: MediaStream) => {
    activeVadEngine = 'silero';
    const { MicVAD: MicVadClass } = await import('@ricky0123/vad-web');
    vad = await MicVadClass.new({
      audioContext,
      getStream: async () => activeStream,
      pauseStream: async () => {},
      resumeStream: async () => activeStream,
      baseAssetPath: VAD_ASSET_BASE_PATH,
      onnxWASMBasePath: VAD_ASSET_BASE_PATH,
      model: 'legacy',
      processorType: 'auto',
      startOnLoad: false,
      submitUserSpeechOnPause: true,
      redemptionMs: options.config.vadRedemptionMs,
      minSpeechMs: options.config.vadMinSpeechMs,
      preSpeechPadMs: options.config.vadPreSpeechPadMs,
      ortConfig: (ort) => {
        ort.env.wasm.numThreads = 1;
        ort.env.logLevel = 'error';
      },
      onSpeechStart: () => {
        speaking = true;
        utteranceId += 1;
        utteranceStartSeconds = elapsedSeconds();
        forcedSplitCount = 0;
        lastInterimAt = performance.now();
        activeBuffer.clear();
        options.onSpeechState(true);
      },
      onVADMisfire: () => {
        speaking = false;
        activeBuffer.clear();
        options.onSpeechState(false);
        options.onUtteranceDiscard(utteranceId);
      },
      onFrameProcessed: (_probs, frame) => {
        options.onLevel(Math.min(1, computeAudioRms(frame) * 5));
        handleSpeechFrameBookkeeping(frame);
      },
      onSpeechEnd: (audio) => {
        emitCompletedSpeech(audio);
      },
    });
    await vad.start();
  };

  try {
    stream = await requestMicrophoneStream();
    if (audioContext.state === 'suspended') {
      await audioContext.resume();
    }

    const [audioTrack] = stream.getAudioTracks();
    if (audioTrack) {
      audioTrack.onended = () => {
        void interruptLive('Live-розпізнавання перервано системою або відключенням мікрофона.');
      };
    }

    audioContext.onstatechange = () => {
      if ((audioContext.state as string) === 'interrupted') {
        void interruptLive('Аудіосесію Live перервано системою.');
      }
    };
    document.addEventListener('visibilitychange', handleVisibilityChange);

    if (activeVadEngine === 'energy') {
      await startEnergyEngine(stream);
    } else {
      try {
        await startSileroEngine(stream);
      } catch (error) {
        if (options.vadPreference === 'auto' && isVadMemoryOrWasmError(error)) {
          const partialVad = vad as MicVAD | null;
          if (partialVad) {
            await partialVad.destroy().catch(() => {});
            vad = null;
          }
          await startEnergyEngine(stream);
          options.onVadFallback?.(
            'Silero VAD перевищив ліміт пам’яті; Live автоматично перемкнувся на енергетичний VAD (RMS+ZCR).',
          );
        } else {
          throw error;
        }
      }
    }

    tickTimer = window.setInterval(() => {
      if (!stopped) {
        options.onTick(elapsedSeconds());
      }
    }, 250);
  } catch (error) {
    stopped = true;
    await cleanupResources(false);
    throw error;
  }

  return {
    activeVadEngine,
    async stop() {
      if (stopped) return;
      stopped = true;
      speaking = false;
      options.onSpeechState(false);
      await cleanupResources(true);
    },
  };
}
