import { NonRealTimeVAD } from '@ricky0123/vad-web';
import { summarizeAudioSegments, type AudioSegmentDiagnostic } from './audioDiagnostics';
import { normalizeVadSpeechRegions } from './speechSegments.js';
import { runVadWithScores } from './vadScores.js';

export interface VadWorkerRequest {
  type: 'run-vad';
  samples: Float32Array;
  sampleRate: number;
}

export interface PrecomputedVadResult {
  segments: Array<{ start: number; end: number }>;
  speechScores: number[];
  frameSamples: number;
  vadDiagnostics: AudioSegmentDiagnostic[];
}

export type VadWorkerResponse =
  | { type: 'vad-result'; result: PrecomputedVadResult }
  | { type: 'error'; message: string };

type WorkerScope = {
  onmessage: ((event: MessageEvent<VadWorkerRequest>) => void) | null;
  postMessage: (message: VadWorkerResponse) => void;
};

const workerSelf = self as unknown as WorkerScope;
const vadAssetBasePath = `${import.meta.env.BASE_URL}vendor/vad/`;

workerSelf.onmessage = async (event: MessageEvent<VadWorkerRequest>) => {
  const { samples, sampleRate } = event.data;

  try {
    const vad = await NonRealTimeVAD.new({
      modelURL: `${vadAssetBasePath}silero_vad_legacy.onnx`,
      ortConfig: (ort) => {
        ort.env.wasm.wasmPaths = vadAssetBasePath;
        ort.env.wasm.numThreads = 1;
      },
    });
    const { speechSegments, speechScores } = await runVadWithScores(vad, samples, sampleRate);
    const normalized = normalizeVadSpeechRegions(speechSegments);
    const vadDiagnostics = summarizeAudioSegments(speechSegments, sampleRate);

    workerSelf.postMessage({
      type: 'vad-result',
      result: {
        segments: normalized.map((segment) => ({
          start: segment.start,
          end: segment.end,
        })),
        speechScores,
        frameSamples: vad.frameSamples,
        vadDiagnostics,
      },
    });
  } catch (error) {
    workerSelf.postMessage({
      type: 'error',
      message: error instanceof Error ? error.message : 'Не вдалося виконати сегментацію мовлення (VAD).',
    });
  }
};
