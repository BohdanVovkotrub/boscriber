export type CatMoodId =
  | 'working'
  | 'juggle'
  | 'fast'
  | 'waiting'
  | 'stretch'
  | 'pacing'
  | 'scratch'
  | 'coffee'
  | 'sausage'
  | 'litter'
  | 'smoke'
  | 'sad'
  | 'rug'
  | 'box'
  | 'tired'
  | 'annoyed'
  | 'almost'
  | 'excited'
  | 'error-shock'
  | 'error-panic';

export type CatTransitionKind = 'none' | 'walk-out-in' | 'pop-bounce' | 'jolt-shake' | 'morph-breath';

export interface CatScene {
  mood: CatMoodId;
  caption: string;
  idleAnimation: 'work' | 'zippy' | 'sway' | 'sip' | 'breathe' | 'lean' | 'bounce' | 'jitter' | 'panic';
}

export const CAT_SCENES: Record<CatMoodId, CatScene>;
export const ALL_CAT_MOODS: CatMoodId[];

export function computeWaitThresholds(durationSeconds?: number | null): {
  calmEnd: number;
  breakStart: number;
  tiredStart: number;
  annoyedStart: number;
};

export function computePartialReliefSeconds(deltaChars?: number): number;

export function estimateRemainingSeconds(options?: {
  percent?: number | null;
  elapsedSeconds?: number;
}): number | null;

export function resolveCatScene(options?: {
  phase?: string;
  percent?: number | null;
  elapsedSeconds?: number;
  effectiveWaitSeconds?: number | null;
  durationSeconds?: number | null;
  remainingSeconds?: number | null;
  hasError?: boolean;
  errorVariant?: number;
  sessionSeed?: number;
}): CatScene;

export function resolveCatTransition(
  fromMood: CatMoodId | null | undefined,
  toMood: CatMoodId,
): CatTransitionKind;
