export interface ScreenWakeLockController {
  acquire: () => Promise<boolean>;
  release: () => Promise<void>;
  isActive: () => boolean;
}

export function createScreenWakeLockController(options?: {
  nav?: { wakeLock?: { request: (type: 'screen') => Promise<{ released?: boolean; release: () => Promise<void>; addEventListener?: (event: string, cb: () => void, opts?: { once?: boolean }) => void }> } } | null;
  doc?: { visibilityState?: string; addEventListener?: (event: string, cb: () => void) => void; removeEventListener?: (event: string, cb: () => void) => void } | null;
}): ScreenWakeLockController;
