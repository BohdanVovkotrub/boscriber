import {
  ALL_FORMATS,
  AudioSampleSink,
  BlobSource,
  BufferTarget,
  Conversion,
  EncodedPacketSink,
  Input,
  Mp4OutputFormat,
  Output,
  type AudioSample,
} from 'mediabunny';
import { createPcmBuffer, resampleSinc } from './pcmBuffer.js';
import { mixChannelsToMono } from './pcmWav.js';
import { concatByteChunks, trimSampleToWindow } from './windowedAudio.js';

export type VideoExtractWorkerRequest =
  | { type: 'probe'; file: File }
  | {
      type: 'extract-window';
      file: File;
      startSeconds: number;
      endSeconds: number;
      targetSampleRate: number;
    }
  | {
      type: 'extract-encoded-window';
      file: File;
      startSeconds: number;
      endSeconds: number;
    }
  | { type: 'remux-audio'; file: File };

export type VideoExtractWorkerResponse =
  | {
      type: 'probe-result';
      durationSeconds: number;
      canStreamDecode: boolean;
      canSlicePackets: boolean;
      audioCodec: string | null;
    }
  | { type: 'no-audio' }
  | { type: 'window-result'; samples: Float32Array }
  | { type: 'encoded-window-result'; buffer: ArrayBuffer; sliceStartSeconds: number }
  | { type: 'remux-result'; buffer: ArrayBuffer }
  | { type: 'error'; message: string };

type WorkerScope = {
  onmessage: ((event: MessageEvent<VideoExtractWorkerRequest>) => void) | null;
  postMessage: (message: VideoExtractWorkerResponse, transfer?: Transferable[]) => void;
};

const workerSelf = self as unknown as WorkerScope;

function readSampleMonoFloat32(sample: AudioSample): Float32Array {
  const numFrames = sample.numberOfFrames;
  const numChannels = sample.numberOfChannels;
  if (numFrames <= 0 || numChannels <= 0) {
    return new Float32Array(0);
  }

  const channels: Float32Array[] = [];
  for (let ch = 0; ch < numChannels; ch += 1) {
    const channelData = new Float32Array(numFrames);
    sample.copyTo(channelData, {
      planeIndex: ch,
      format: 'f32-planar',
    });
    channels.push(channelData);
  }
  return mixChannelsToMono(channels);
}

workerSelf.onmessage = async (event: MessageEvent<VideoExtractWorkerRequest>) => {
  const request = event.data;
  const input = new Input({
    source: new BlobSource(request.file, {
      // Keep internal read cache lean (1 MiB instead of default 8 MiB) for iOS Safari RAM headroom
      maxCacheSize: 1 * 1024 * 1024,
    }),
    formats: ALL_FORMATS,
  });

  try {
    const audioTrack = await input.getPrimaryAudioTrack();
    if (!audioTrack) {
      workerSelf.postMessage({ type: 'no-audio' });
      return;
    }

    if (request.type === 'probe') {
      // Use lightweight metadata duration (reads ~128 KB Xing/moov header) instead of computeDuration()
      // which linearly scans entire 50+ MB MP3 files and allocates ~90k frame objects in iOS WebKit RAM.
      const [metadataDuration, canStreamDecode] = await Promise.all([
        audioTrack.getDurationFromMetadata().catch(() => null),
        audioTrack.canDecode().catch(() => false),
      ]);
      const durationSeconds =
        typeof metadataDuration === 'number' && Number.isFinite(metadataDuration) && metadataDuration > 0
          ? metadataDuration
          : 0;
      const audioCodec = audioTrack.codec ?? null;
      // Standalone frame-independent codecs (like MP3) can be packet-sliced into tiny windows
      // even on browsers whose WebCodecs AudioDecoder does not decode MP3 (e.g. iOS Safari).
      const canSlicePackets = audioCodec === 'mp3';
      workerSelf.postMessage({
        type: 'probe-result',
        durationSeconds,
        canStreamDecode,
        canSlicePackets,
        audioCodec,
      });
      return;
    }

    if (request.type === 'extract-encoded-window') {
      const sink = new EncodedPacketSink(audioTrack);
      const prerollStart = Math.max(0, request.startSeconds - 0.15);
      const startPacket =
        prerollStart <= 0
          ? await sink.getFirstPacket()
          : (await sink.getPacket(prerollStart)) ?? (await sink.getFirstPacket());
      if (!startPacket) {
        workerSelf.postMessage({
          type: 'encoded-window-result',
          buffer: new ArrayBuffer(0),
          sliceStartSeconds: request.startSeconds,
        });
        return;
      }

      const endPacket = (await sink.getPacket(request.endSeconds + 0.15)) ?? undefined;
      const chunks: Uint8Array[] = [];
      let sliceStartSeconds: number | null = null;

      for await (const pkt of sink.packets(startPacket, endPacket)) {
        if (sliceStartSeconds === null) {
          sliceStartSeconds = pkt.timestamp;
        }
        chunks.push(pkt.data);
      }

      const merged = concatByteChunks(chunks);
      const transferable = new ArrayBuffer(merged.byteLength);
      new Uint8Array(transferable).set(merged);
      workerSelf.postMessage(
        {
          type: 'encoded-window-result',
          buffer: transferable,
          sliceStartSeconds: sliceStartSeconds ?? request.startSeconds,
        },
        [transferable],
      );
      return;
    }

    if (request.type === 'extract-window') {
      const sink = new AudioSampleSink(audioTrack);
      const pcm = createPcmBuffer(request.targetSampleRate);
      // Batch decoded mono samples (~5s at native rate, <1 MB) before windowed-sinc resampling
      // so there are no per-AAC-frame boundary glitches and full anti-aliasing filtering applies.
      let nativeRate = 0;
      let rawBatch = createPcmBuffer(request.targetSampleRate);
      const flushRawBatch = () => {
        if (rawBatch.getSampleCount() === 0 || nativeRate <= 0) return;
        const rawBlock = rawBatch.toFloat32Array();
        rawBatch.clear();
        pcm.append(resampleSinc(rawBlock, nativeRate, request.targetSampleRate));
      };

      for await (const sample of sink.samples(request.startSeconds, request.endSeconds)) {
        try {
          const mono = readSampleMonoFloat32(sample);
          const trimmed = trimSampleToWindow(mono, {
            sampleTimestamp: sample.timestamp,
            sampleRate: sample.sampleRate,
            windowStart: request.startSeconds,
            windowEnd: request.endSeconds,
          });
          if (trimmed.length > 0) {
            if (nativeRate !== 0 && nativeRate !== sample.sampleRate) {
              flushRawBatch();
            }
            nativeRate = sample.sampleRate;
            rawBatch.append(trimmed);
            if (rawBatch.getSampleCount() >= nativeRate * 5) {
              flushRawBatch();
            }
          }
        } finally {
          sample.close();
        }
      }

      flushRawBatch();
      const samples = pcm.toFloat32Array();
      pcm.clear();
      workerSelf.postMessage({ type: 'window-result', samples }, [samples.buffer]);
      return;
    }

    if (request.type === 'remux-audio') {
      const target = new BufferTarget();
      const output = new Output({
        format: new Mp4OutputFormat(),
        target,
      });
      const conversion = await Conversion.init({
        input,
        output,
        video: { discard: true },
      });
      if (!conversion.isValid) {
        workerSelf.postMessage({ type: 'error', message: 'Не вдалося перепакувати аудіодоріжку.' });
        return;
      }
      await conversion.execute();
      if (!target.buffer || target.buffer.byteLength === 0) {
        workerSelf.postMessage({ type: 'error', message: 'Порожній результат перепакування аудіо.' });
        return;
      }
      workerSelf.postMessage({ type: 'remux-result', buffer: target.buffer }, [target.buffer]);
    }
  } catch (error) {
    workerSelf.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : 'Не вдалося прочитати відеофайл.',
    });
  } finally {
    input.dispose();
  }
};
