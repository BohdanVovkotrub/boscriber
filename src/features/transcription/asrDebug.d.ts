export type AsrDebugEvent = {
  timestamp: string;
  event: string;
  [key: string]: unknown;
};

export function createAsrDebugLogger(
  enabled: boolean,
  sink: (record: AsrDebugEvent) => void,
): (event: string, details?: Record<string, unknown>) => void;
