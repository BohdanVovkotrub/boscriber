export function copyTextWithFallback(
  text: string,
  options?: {
    clipboard?: Pick<Clipboard, 'writeText'> | null;
    doc?: Document | null;
  },
): Promise<{ ok: boolean; method: 'clipboard' | 'execCommand' | 'manual' | 'none' }>;
