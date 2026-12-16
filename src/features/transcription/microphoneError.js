/** Maps browser microphone and secure-context failures into clear Ukrainian messages. */
export function mapMicrophoneError(error, { isSecureContext = true, hasMediaDevices = true } = {}) {
  if (!isSecureContext) {
    return 'Доступ до мікрофона можливий лише через HTTPS або localhost. Відкрийте застосунок за захищеною адресою.';
  }
  if (!hasMediaDevices) {
    return 'Цей браузер не надає доступ до мікрофона (MediaDevices API недоступний).';
  }

  const name = error && typeof error === 'object' && 'name' in error ? String(error.name) : '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Доступ до мікрофона заборонено. Дозвольте використання мікрофона в налаштуваннях браузера.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'Мікрофон не знайдено. Підключіть мікрофон і спробуйте ще раз.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Мікрофон зараз зайнятий іншим застосунком або недоступний для запису.';
  }
  if (name === 'OverconstrainedError') {
    return 'Мікрофон не підтримує запитані параметри запису.';
  }
  if (name === 'SecurityError') {
    return 'Браузер заблокував мікрофон із міркувань безпеки. Перевірте HTTPS-з’єднання та сертифікат.';
  }

  if (error instanceof Error && error.message) {
    return error.message;
  }
  return 'Не вдалося запустити запис із мікрофона.';
}
