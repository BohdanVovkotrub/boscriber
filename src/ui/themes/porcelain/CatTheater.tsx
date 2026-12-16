import { useEffect, useRef, useState } from 'react';
import {
  resolveCatTransition,
  type CatScene,
  type CatTransitionKind,
} from '../../catMood.js';
import { DoodleCatSvg } from './DoodleCatSvg';

interface CatTheaterProps {
  scene: CatScene;
  compact?: boolean;
}

export function CatTheater({ scene, compact = false }: CatTheaterProps) {
  const [displayed, setDisplayed] = useState<CatScene>(scene);
  const [outgoing, setOutgoing] = useState<CatScene | null>(null);
  const [transitionKind, setTransitionKind] = useState<CatTransitionKind>('none');
  const [transitionTick, setTransitionTick] = useState(0);
  const cleanupTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (scene.mood === displayed.mood && scene.caption === displayed.caption) {
      return;
    }

    if (scene.mood === displayed.mood) {
      setDisplayed(scene);
      return;
    }

    const kind = resolveCatTransition(displayed.mood, scene.mood);
    setOutgoing(displayed);
    setDisplayed(scene);
    setTransitionKind(kind);
    setTransitionTick((tick) => tick + 1);

    if (cleanupTimerRef.current !== null) {
      window.clearTimeout(cleanupTimerRef.current);
    }
    const durationMs = kind === 'walk-out-in' ? 660 : 520;
    cleanupTimerRef.current = window.setTimeout(() => {
      setOutgoing(null);
      setTransitionKind('none');
      cleanupTimerRef.current = null;
    }, durationMs);
  }, [scene, displayed]);

  useEffect(() => {
    return () => {
      if (cleanupTimerRef.current !== null) {
        window.clearTimeout(cleanupTimerRef.current);
      }
    };
  }, []);

  return (
    <div className={`pw-cat-theater${compact ? ' is-compact' : ''}`}>
      <div className="pw-cat-stage" aria-hidden="true">
        {outgoing && (
          <div
            key={`out-${outgoing.mood}-${transitionTick}`}
            className={`pw-cat-layer is-outgoing is-tx-${transitionKind}`}
          >
            <DoodleCatSvg mood={outgoing.mood} />
          </div>
        )}
        <div
          key={`in-${displayed.mood}-${transitionTick}`}
          className={`pw-cat-layer is-current${
            transitionKind !== 'none' ? ` is-tx-${transitionKind}` : ` is-idle-${displayed.idleAnimation}`
          }`}
        >
          <DoodleCatSvg mood={displayed.mood} />
        </div>
      </div>
      <p key={`cap-${displayed.mood}-${displayed.caption}`} className="pw-cat-caption">
        {displayed.caption}
      </p>
    </div>
  );
}
