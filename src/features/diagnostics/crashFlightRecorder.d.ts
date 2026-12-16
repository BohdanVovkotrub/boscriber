export const FLIGHT_RECORDER_STORAGE_KEY: string;
export const MAX_FLIGHT_LOG_ENTRIES: number;

export interface FlightLogEntry {
  ts: number;
  relMs: number;
  event: string;
  data?: Record<string, string | number | boolean | null>;
}

export interface FlightInterruptedOperation {
  operation: string;
  modelId: string;
  startedAt: number;
  lastEvent: string;
  lastEventAt: number;
  detectedAt: number;
}

export interface FlightRecorderSnapshot {
  sessionId: string;
  entries: FlightLogEntry[];
  inFlight: {
    operation: string;
    modelId: string;
    startedAt: number;
    lastEvent: string;
    lastEventAt: number;
  } | null;
  interruptedPrevious: FlightInterruptedOperation | null;
  hasCrash: boolean;
}

export function initFlightRecorderSession(
  meta?: Record<string, unknown>,
  storage?: Storage | null,
  now?: number,
): {
  crashDetected: boolean;
  interruptedPrevious: FlightInterruptedOperation | null;
  entriesCount: number;
};

export function recordFlightEvent(
  event: string,
  data?: Record<string, unknown>,
  storage?: Storage | null,
  now?: number,
): void;

export function markFlightOperationStart(
  operation: string,
  data?: Record<string, unknown>,
  storage?: Storage | null,
  now?: number,
): void;

export function markFlightOperationEnd(
  operation: string,
  status?: string,
  data?: Record<string, unknown>,
  storage?: Storage | null,
  now?: number,
): void;

export function readFlightRecorderSnapshot(storage?: Storage | null): FlightRecorderSnapshot;
export function clearFlightRecorder(storage?: Storage | null): void;
export function formatFlightLogText(snapshot?: FlightRecorderSnapshot): string;
