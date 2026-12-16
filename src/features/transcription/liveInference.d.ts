export function isEmptyDecoderOutputError(error: unknown): boolean;

export function disposePipelineSafely(
  pipelinePromise: Promise<{ dispose?: () => Promise<unknown>; model?: { dispose?: () => Promise<unknown> } }> | null,
): Promise<boolean>;

export function resolveLiveSegmentLanguage(options: {
  requestedLanguage: string | null;
  utteranceId: number;
  isInterim: boolean;
  cachedUtterance: { utteranceId: number; language: string } | null;
  probeLanguage: () => Promise<string | null>;
}): Promise<{ language: string | null; probed: boolean; fromCache: boolean }>;
