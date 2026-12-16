export type WhisperLanguageCandidate = {
  language: string;
  probability: number;
};

export function extractFirstGeneratedTokenId(output: unknown): number | null;
export function parseWhisperLanguageToken(token: string): string | null;
export function getWhisperLanguageCode(
  output: unknown,
  decodeToken: (tokenIds: number[], options?: Record<string, unknown>) => string,
): string | null;
export function extractWhisperLanguageCandidates(
  logitsData: ArrayLike<number> | null | undefined,
  langToId: Record<string, number> | null | undefined,
  limit?: number,
): WhisperLanguageCandidate[];
