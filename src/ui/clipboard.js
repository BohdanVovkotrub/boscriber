/**
 * Copies text using the Async Clipboard API with a legacy `execCommand('copy')`
 * fallback for restricted contexts (e.g. Safari/iOS self-signed origins).
 */
export async function copyTextWithFallback(
  text,
  {
    clipboard = globalThis.navigator?.clipboard,
    doc = globalThis.document,
  } = {},
) {
  if (!text) return { ok: false, method: 'none' };

  if (clipboard && typeof clipboard.writeText === 'function') {
    try {
      await clipboard.writeText(text);
      return { ok: true, method: 'clipboard' };
    } catch {
      // Fall through to legacy textarea copy.
    }
  }

  if (doc && typeof doc.createElement === 'function' && doc.body && typeof doc.execCommand === 'function') {
    const textarea = doc.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.top = '-9999px';
    textarea.style.left = '-9999px';
    doc.body.appendChild(textarea);
    try {
      textarea.focus();
      textarea.select();
      if (typeof textarea.setSelectionRange === 'function') {
        textarea.setSelectionRange(0, text.length);
      }
      const copied = Boolean(doc.execCommand('copy'));
      if (copied) {
        return { ok: true, method: 'execCommand' };
      }
    } catch {
      // Fall through to manual selection guidance.
    } finally {
      doc.body.removeChild(textarea);
    }
  }

  return { ok: false, method: 'manual' };
}
