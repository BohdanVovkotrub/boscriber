export const AUDIO_FILE_ACCEPT =
  'audio/*,.m4a,.mp3,.wav,.aac,.ogg,.opus,.flac,.webm,.caf,.aif,.aiff,audio/mp4,audio/x-m4a';

export const VIDEO_FILE_ACCEPT =
  'video/*,.mp4,.mov,.m4v,.webm,.mkv,.3gp,.ogv,.ts,.mts,video/mp4,video/quicktime,video/webm,video/x-matroska';

export const MEDIA_FILE_ACCEPT = `${AUDIO_FILE_ACCEPT},${VIDEO_FILE_ACCEPT}`;

const SUPPORTED_AUDIO_EXTENSION = /\.(m4a|mp3|wav|aac|ogg|opus|flac|webm|caf|aif|aiff|m4b|amr|wma)$/i;
const AUDIO_ONLY_EXTENSION = /\.(m4a|mp3|wav|aac|ogg|opus|flac|caf|aif|aiff|m4b|amr|wma)$/i;
const SUPPORTED_VIDEO_EXTENSION = /\.(mp4|mov|m4v|webm|mkv|3gp|ogv|ts|mts)$/i;

/**
 * Checks whether a selected File looks like supported audio.
 * iOS Files picker often reports an empty or generic MIME type for `.m4a` / Voice Memos,
 * so known audio extensions are accepted as a fallback.
 */
export function isSupportedAudioFile(file) {
  if (!file || typeof file !== 'object') return false;
  const mimeType = typeof file.type === 'string' ? file.type.trim().toLowerCase() : '';
  if (mimeType.startsWith('audio/')) return true;

  const fileName = typeof file.name === 'string' ? file.name.trim() : '';
  if (!SUPPORTED_AUDIO_EXTENSION.test(fileName)) return false;

  return (
    mimeType === '' ||
    mimeType === 'application/octet-stream' ||
    mimeType === 'video/mp4' ||
    mimeType === 'video/webm'
  );
}

/**
 * Checks whether a selected File is a supported video file whose audio track can be extracted.
 * Explicitly excludes audio-only extensions like `.m4a` even when iOS tags them as `video/mp4`.
 */
export function isVideoFile(file) {
  if (!file || typeof file !== 'object') return false;
  const mimeType = typeof file.type === 'string' ? file.type.trim().toLowerCase() : '';
  const fileName = typeof file.name === 'string' ? file.name.trim() : '';

  if (AUDIO_ONLY_EXTENSION.test(fileName)) return false;
  if (mimeType.startsWith('video/')) return true;
  if (mimeType.startsWith('audio/')) return false;

  if (!SUPPORTED_VIDEO_EXTENSION.test(fileName)) return false;
  // Treat bare `.webm` with empty MIME conservatively as audio unless tagged video/webm,
  // while `.mp4/.mov/.m4v/.mkv/.3gp/.ogv/.ts/.mts` with empty/generic MIME are video.
  if (/\.webm$/i.test(fileName)) return false;

  return mimeType === '' || mimeType === 'application/octet-stream';
}

/** Checks whether a selected File is either supported audio or supported video. */
export function isSupportedMediaFile(file) {
  return isSupportedAudioFile(file) || isVideoFile(file);
}
