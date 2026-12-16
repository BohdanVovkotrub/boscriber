import { useWhisperController } from './useWhisperController';
import { PorcelainWorkspace } from '../ui/themes/porcelain/PorcelainWorkspace';

/**
 * Root app component: binds the headless Whisper controller to the active UI theme.
 * Swapping the visual design requires only replacing the theme component below.
 */
export function App() {
  const vm = useWhisperController();
  return <PorcelainWorkspace vm={vm} />;
}
