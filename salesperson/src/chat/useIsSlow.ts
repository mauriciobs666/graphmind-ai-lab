// Whether the agent has been at the visitor's message for longer than usual.
import { useEffect, useRef, useState } from 'react';
import type { TurnPhase } from '../api/endpoints';

/** 19 of 20 answers are there after about 8 seconds. */
export const SLOW_AFTER_MS = 15_000;

/** Kept over a reload of this tab. */
const KEY = 'salesperson.turnStart';

interface Start {
  /** By this computer's clock: the server's may differ. */
  at: number;
  /** The message the agent is at. */
  messageId: string | undefined;
}

function loadStart(): Start | null {
  try {
    return JSON.parse(window.sessionStorage.getItem(KEY) ?? 'null') as Start | null;
  } catch {
    return null;
  }
}

function saveStart(start: Start | null): void {
  try {
    if (start) window.sessionStorage.setItem(KEY, JSON.stringify(start));
    else window.sessionStorage.removeItem(KEY);
  } catch {
    // Without storage the time starts again after a reload.
  }
}

/** Counted from the moment this tab first saw the agent at work on the message. Waiting in
 * the queue does not count. `messageId` is the visitor's last message, if it is known. */
export function useIsSlow(phase: TurnPhase | undefined, messageId: string | undefined): boolean {
  const start = useRef<Start>(null);
  const [isSlow, setIsSlow] = useState(false);

  useEffect(() => {
    if (phase !== 'thinking') {
      start.current = null;
      setIsSlow(false);
      if (phase) saveStart(null); // without a phase, the page has only just been loaded
      return;
    }
    const now = Date.now();
    const seen = start.current;
    const isSame = seen && (!seen.messageId || !messageId || seen.messageId === messageId);
    let at = isSame ? seen.at : now;
    const saved = messageId ? loadStart() : null;
    if (saved && saved.messageId === messageId) at = Math.min(at, saved.at);
    start.current = { at, messageId: messageId ?? seen?.messageId };
    if (messageId) saveStart(start.current);

    const rest = at + SLOW_AFTER_MS - now;
    setIsSlow(rest <= 0);
    const timer = setTimeout(() => setIsSlow(true), rest);
    return () => clearTimeout(timer);
  }, [phase, messageId]);

  return isSlow && phase === 'thinking';
}
