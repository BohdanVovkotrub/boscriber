export interface BridgedOnnxSession {
  inputNames: string[];
  outputNames: string[];
  inputMetadata: readonly unknown[];
  outputMetadata: readonly unknown[];
  config: Record<string, unknown>;
  run: (ortFeed: Record<string, unknown>) => Promise<Record<string, unknown>>;
  release: () => Promise<void>;
}

export function createOrtSessionBridge(
  ortSession: {
    inputNames?: readonly string[];
    outputNames?: readonly string[];
    inputMetadata?: readonly unknown[];
    outputMetadata?: readonly unknown[];
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    run: (feeds: Record<string, any>) => Promise<Record<string, any>>;
    release?: () => Promise<void>;
  },
  options?: {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    OrtTensor?: new (type: any, data: any, dims: readonly number[]) => any;
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    TransformersTensor?: new (type: any, data: any, dims: readonly number[]) => {
      ort_tensor?: unknown;
      dispose?: () => void;
    };
    sessionConfig?: Record<string, unknown>;
  },
): BridgedOnnxSession;

export function configureDecoderOnlyWhisperModel<T extends object>(model: T): T;

export function decodeHiddenStateWithModel(options: {
  model: {
    config?: { max_target_positions?: number };
    generation_config?: { lang_to_id?: Record<string, number> };
    generate: (opts: Record<string, unknown>) => Promise<unknown>;
  };
  tokenizer: { decode: (tokenIds: number[], opts?: Record<string, unknown>) => string };
  TransformersTensor: new (type: string, data: Float32Array, dims: readonly number[]) => {
    dispose?: () => void;
  };
  hiddenStatesFloat32: Float32Array;
  dims: [number, number, number];
  language?: string | null;
  numBeams?: number;
  maxNewTokens?: number;
  noRepeatNgramSize?: number;
  streamer?: unknown;
}): Promise<{ text: string; language?: string }>;
