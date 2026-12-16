export const AUDIO_FILE_ACCEPT: string;
export const VIDEO_FILE_ACCEPT: string;
export const MEDIA_FILE_ACCEPT: string;
export function isSupportedAudioFile(file: Pick<File, 'name' | 'type'> | null | undefined): boolean;
export function isVideoFile(file: Pick<File, 'name' | 'type'> | null | undefined): boolean;
export function isSupportedMediaFile(file: Pick<File, 'name' | 'type'> | null | undefined): boolean;
