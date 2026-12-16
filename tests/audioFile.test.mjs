import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AUDIO_FILE_ACCEPT,
  isSupportedAudioFile,
  isSupportedMediaFile,
  isVideoFile,
  MEDIA_FILE_ACCEPT,
  VIDEO_FILE_ACCEPT,
} from '../src/features/transcription/audioFile.js';

test('includes explicit .m4a, common audio, and video extensions for iOS/Android/desktop picker compatibility', () => {
  assert.match(AUDIO_FILE_ACCEPT, /audio\/\*/);
  assert.match(AUDIO_FILE_ACCEPT, /\.m4a/);
  assert.match(AUDIO_FILE_ACCEPT, /audio\/x-m4a/);
  assert.match(AUDIO_FILE_ACCEPT, /audio\/mp4/);

  assert.match(VIDEO_FILE_ACCEPT, /video\/\*/);
  assert.match(VIDEO_FILE_ACCEPT, /\.mp4/);
  assert.match(VIDEO_FILE_ACCEPT, /\.mov/);
  assert.match(VIDEO_FILE_ACCEPT, /\.webm/);
  assert.match(MEDIA_FILE_ACCEPT, /audio\/\*/);
  assert.match(MEDIA_FILE_ACCEPT, /video\/\*/);
});

test('accepts standard audio MIME types and iOS .m4a files without misclassifying them as video', () => {
  assert.equal(isSupportedAudioFile({ name: 'clip.mp3', type: 'audio/mpeg' }), true);
  assert.equal(isSupportedAudioFile({ name: '1.m4a', type: '' }), true);
  assert.equal(isSupportedAudioFile({ name: '1.m4a', type: 'application/octet-stream' }), true);
  assert.equal(isSupportedAudioFile({ name: 'Voice Memo.M4A', type: 'video/mp4' }), true);
  assert.equal(isSupportedAudioFile({ name: 'notes.caf', type: '' }), true);

  assert.equal(isVideoFile({ name: 'Voice Memo.M4A', type: 'video/mp4' }), false);
  assert.equal(isVideoFile({ name: 'clip.mp3', type: 'audio/mpeg' }), false);
});

test('identifies supported video files including iPhone MOV and Android MP4 with empty MIME', () => {
  assert.equal(isVideoFile({ name: 'interview.mp4', type: 'video/mp4' }), true);
  assert.equal(isVideoFile({ name: 'IMG_1024.MOV', type: 'video/quicktime' }), true);
  assert.equal(isVideoFile({ name: 'IMG_1024.MOV', type: '' }), true);
  assert.equal(isVideoFile({ name: 'recording.mkv', type: 'application/octet-stream' }), true);
  assert.equal(isVideoFile({ name: 'screencast.webm', type: 'video/webm' }), true);

  assert.equal(isSupportedMediaFile({ name: 'IMG_1024.MOV', type: '' }), true);
  assert.equal(isSupportedMediaFile({ name: 'interview.mp4', type: 'video/mp4' }), true);
});

test('rejects non-media files and invalid inputs', () => {
  assert.equal(isSupportedAudioFile({ name: 'photo.jpg', type: 'image/jpeg' }), false);
  assert.equal(isSupportedAudioFile({ name: 'document.pdf', type: 'application/pdf' }), false);
  assert.equal(isSupportedAudioFile({ name: 'movie.mp4', type: 'video/mp4' }), false);
  assert.equal(isSupportedMediaFile({ name: 'photo.jpg', type: 'image/jpeg' }), false);
  assert.equal(isSupportedMediaFile({ name: 'document.pdf', type: 'application/pdf' }), false);
  assert.equal(isSupportedMediaFile(null), false);
});
