import assert from 'node:assert/strict';
import test from 'node:test';
import { mapMicrophoneError } from '../src/features/transcription/microphoneError.js';

test('explains insecure context and missing MediaDevices clearly', () => {
  assert.match(mapMicrophoneError(null, { isSecureContext: false, hasMediaDevices: true }), /HTTPS/);
  assert.match(mapMicrophoneError(null, { isSecureContext: true, hasMediaDevices: false }), /MediaDevices/);
});

test('maps standard DOMException microphone errors into actionable Ukrainian messages', () => {
  assert.match(mapMicrophoneError({ name: 'NotAllowedError' }), /заборонено/i);
  assert.match(mapMicrophoneError({ name: 'NotFoundError' }), /не знайдено/i);
  assert.match(mapMicrophoneError({ name: 'NotReadableError' }), /зайнятий/i);
  assert.match(mapMicrophoneError({ name: 'SecurityError' }), /безпеки/i);
  assert.equal(mapMicrophoneError(new Error('Custom error')), 'Custom error');
});
