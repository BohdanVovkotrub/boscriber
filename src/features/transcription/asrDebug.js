const PRIVATE_FIELD_NAMES = /^(audio|samples|waveform|buffer|text|transcript|tokenIds|token_ids|logits|error|stack)$/i;

/** Creates opt-in structured diagnostics without exposing audio or recognized text. */
export function createAsrDebugLogger(enabled, sink) {
  return (event, details = {}) => {
    if (!enabled) return;
    const sanitized = details && typeof details === 'object' && !Array.isArray(details) && !isBinaryPayload(details)
      ? sanitizeFields(details)
      : {};
    sink({
      timestamp: new Date().toISOString(),
      event,
      ...sanitized,
    });
  };
}

function isBinaryPayload(value) {
  return (
    ArrayBuffer.isView(value) ||
    value instanceof ArrayBuffer ||
    (typeof SharedArrayBuffer !== 'undefined' && value instanceof SharedArrayBuffer) ||
    (typeof Blob !== 'undefined' && value instanceof Blob)
  );
}

function sanitizeFields(value) {
  if (isBinaryPayload(value)) return undefined;
  if (Array.isArray(value)) {
    return value
      .filter((item) => !isBinaryPayload(item))
      .map((item) => sanitizeFields(item));
  }
  if (!value || typeof value !== 'object') return value;

  return Object.fromEntries(
    Object.entries(value)
      .filter(([key, item]) => !PRIVATE_FIELD_NAMES.test(key) && !isBinaryPayload(item))
      .map(([key, item]) => [key, sanitizeFields(item)]),
  );
}
