/**
 * Safe wrapper around the browser Screen Wake Lock API (supported in iOS 16.4+/18+ Safari,
 * Android Chrome, and Desktop Chrome). Automatically re-acquires the lock when the page
 * returns to the foreground while an operation is still active, and never throws when unsupported.
 */
export function createScreenWakeLockController({
  nav = typeof navigator !== 'undefined' ? navigator : null,
  doc = typeof document !== 'undefined' ? document : null,
} = {}) {
  let sentinel = null;
  let desired = false;
  let attached = false;
  let pendingRequest = false;

  async function requestLock() {
    if (!desired || pendingRequest || sentinel) return false;
    const wakeLock = nav?.wakeLock;
    if (!wakeLock || typeof wakeLock.request !== 'function') return false;
    if (doc && typeof doc.visibilityState === 'string' && doc.visibilityState !== 'visible') {
      return false;
    }

    pendingRequest = true;
    try {
      const nextSentinel = await wakeLock.request('screen');
      if (!desired) {
        await nextSentinel?.release?.().catch?.(() => {});
        return false;
      }
      sentinel = nextSentinel;
      sentinel?.addEventListener?.(
        'release',
        () => {
          if (sentinel === nextSentinel) {
            sentinel = null;
          }
        },
        { once: true },
      );
      return true;
    } catch {
      // Silently ignore rejections (e.g. Low Power Mode, browser policy, or hidden tab).
      return false;
    } finally {
      pendingRequest = false;
    }
  }

  function onVisibilityChange() {
    if (desired && doc?.visibilityState === 'visible' && !sentinel) {
      void requestLock();
    }
  }

  function attachListener() {
    if (!attached && doc && typeof doc.addEventListener === 'function') {
      doc.addEventListener('visibilitychange', onVisibilityChange);
      attached = true;
    }
  }

  function detachListener() {
    if (attached && doc && typeof doc.removeEventListener === 'function') {
      doc.removeEventListener('visibilitychange', onVisibilityChange);
      attached = false;
    }
  }

  return {
    async acquire() {
      desired = true;
      attachListener();
      return requestLock();
    },
    async release() {
      desired = false;
      detachListener();
      const active = sentinel;
      sentinel = null;
      if (active && typeof active.release === 'function') {
        try {
          await active.release();
        } catch {
          // Ignore already-released sentinel errors.
        }
      }
    },
    isActive() {
      return Boolean(sentinel && !sentinel.released);
    },
  };
}
