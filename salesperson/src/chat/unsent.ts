// The message whose fate is not known yet, kept over a reload of this tab.
const KEY = 'salesperson.unsent';

export interface Unsent {
  participantId: string;
  text: string;
  /** The conversation it was written in. */
  visit: string | null;
  /** The messages that were there before it. */
  knownIds: string[];
}

export function loadUnsent(participantId: string): Unsent | null {
  try {
    const unsent = JSON.parse(window.sessionStorage.getItem(KEY) ?? 'null') as Unsent | null;
    return unsent?.participantId === participantId ? unsent : null;
  } catch {
    return null;
  }
}

/** `null` when its fate is known. */
export function saveUnsent(unsent: Unsent | null): void {
  try {
    if (unsent) window.sessionStorage.setItem(KEY, JSON.stringify(unsent));
    else window.sessionStorage.removeItem(KEY);
  } catch {
    // Without storage a reload forgets it.
  }
}
