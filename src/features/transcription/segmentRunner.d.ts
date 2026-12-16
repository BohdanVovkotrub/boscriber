export function runSegmentsWithFallback<TSegment, TResult>(
  segments: TSegment[],
  initialDevice: 'webgpu' | 'wasm',
  runSegment: (segment: TSegment, device: 'webgpu' | 'wasm', index: number) => Promise<TResult>,
  loadWasm: () => Promise<void>,
  onFallback?: (index: number, error: unknown) => void,
): Promise<TResult[]>;
