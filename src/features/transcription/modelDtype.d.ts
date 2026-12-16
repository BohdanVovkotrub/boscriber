import type { WhisperDtype, WhisperDtypeConfig } from '../models/modelCatalog';

export function selectModelDtype(
  device: 'webgpu' | 'wasm',
  wasmDtype: WhisperDtypeConfig,
  webgpuDtype: Record<string, WhisperDtype>,
  options?: { hasShaderF16?: boolean; webgpuFp16Dtype?: Record<string, WhisperDtype> },
): WhisperDtypeConfig;

export function buildOnnxSessionOptions(
  device: 'webgpu' | 'wasm',
  options?: { isIos?: boolean },
): { enableCpuMemArena: boolean; enableMemPattern: boolean } | undefined;

export function buildSplitOnnxSessionOptions(
  device: 'webgpu' | 'wasm',
  options?: { isIos?: boolean },
): {
  enableCpuMemArena?: boolean;
  enableMemPattern?: boolean;
  graphOptimizationLevel?: 'disabled' | 'basic' | 'extended' | 'all';
  extra?: { session?: Record<string, string> };
};

export type SplitExecutionProviderEntry =
  | 'wasm'
  | 'webgpu'
  | {
      name: 'webgpu';
      storageBufferCacheMode?: 'disabled' | 'lazyRelease' | 'simple' | 'bucket';
      uniformBufferCacheMode?: 'disabled' | 'lazyRelease' | 'simple' | 'bucket';
      defaultBufferCacheMode?: 'disabled' | 'lazyRelease' | 'simple' | 'bucket';
    };

export function buildSplitExecutionProviders(
  device: 'webgpu' | 'wasm',
  options?: { isIos?: boolean },
): SplitExecutionProviderEntry[];
