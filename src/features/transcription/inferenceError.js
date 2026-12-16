export class WebGpuInferenceError extends Error {
  constructor(cause) {
    const detail = cause instanceof Error ? cause.message : String(cause);
    super(`Помилка під час WebGPU inference: ${detail}`, { cause });
    this.name = 'WebGpuInferenceError';
  }
}
