// Reading the visitor's conversation: whole when it can have changed anywhere,
// otherwise only its newest part (docs/plans/cyber-storefront.md §3.4, §3.5).
//
// Only the shop's first message is ever rewritten, and only before the visitor has
// written one. So a conversation is read whole until `/state` has said that the
// language is fixed, and once more after that. From then on it only grows.
import { type MessageRow, type StateResponse, getMessages, getState } from '../api/endpoints';
import { POLL_INTERVAL_MS } from '../api/polling';

export interface Conversation {
  /** Oldest first. */
  rows: MessageRow[];
  /** The `visit` that `/state` had named when this was read. */
  visit: string | null;
  /** Read whole after the visitor's first message: from here on it only grows. */
  isSettled: boolean;
  /** The newest message, once it is certain that the turn it belongs to has failed and
   * posted nothing after it. */
  failedAt?: string;
  /** Read in this pause between two turns (`useConversation`), so with the answer to the
   * last one. `undefined` when a turn was going on, or nobody knew. */
  readInPause?: number;
}

/** How far back a read of the newest part goes. More than nothing, so that no
 * message is missed when the server's clock was set back a little. */
const OVERLAP_MS = 60_000;

/** The server's order. */
const byAge = (a: MessageRow, b: MessageRow) =>
  a.createdAt - b.createdAt || (a.msgId < b.msgId ? -1 : 1);

/** `rows` with `fresh` in them: the newer text where both have a message. */
export function withMessages(rows: readonly MessageRow[], fresh: readonly MessageRow[]): MessageRow[] {
  const byId = new Map([...rows, ...fresh].map((row) => [row.msgId, row]));
  return [...byId.values()].sort(byAge);
}

/** `last` is what was read before; `state` what `/state` last said, read before this
 * begins. A newer `state` could speak of a message that this read does not have. */
export async function readConversation(
  authHeader: string,
  last: Conversation | undefined,
  state: Pick<StateResponse, 'visit' | 'languageLocked'> | undefined,
  signal?: AbortSignal,
): Promise<Conversation> {
  const visit = state?.visit ?? null;
  const isSettled = state?.languageLocked ?? false;
  const newest = last?.rows.at(-1);
  if (newest && last?.isSettled && isSettled && last.visit === visit) {
    const since = Math.max(0, newest.createdAt - OVERLAP_MS);
    const fresh = await getMessages(authHeader, { since, signal });
    // Without the newest message we know, a reset has ended that conversation.
    if (fresh.some(({ msgId }) => msgId === newest.msgId)) {
      return { rows: withMessages(last.rows, fresh), visit, isSettled };
    }
  }
  const rows = await getMessages(authHeader, { signal });
  // A reset between two pages: only the conversation that goes on.
  const threadId = rows.at(-1)?.threadId;
  return { rows: rows.filter((row) => row.threadId === threadId), visit, isSettled };
}

export const hasFailed = (state: Pick<StateResponse, 'turn'> | undefined): boolean =>
  state?.turn.state === 'idle' && state.turn.lastTurn === 'failed';

/** `readConversation`, and what `failedAt` says. `/state` does not name the message that
 * its `failed` is about, and what was read last can be older than the newest message: from
 * a turn before it, or from before a checkout. So `/state` is asked once more when the
 * newest message is known, and the messages after that. */
export async function readWithFailure(
  authHeader: string,
  last: Conversation | undefined,
  state: StateResponse | undefined,
  signal?: AbortSignal,
): Promise<Conversation> {
  const known = last?.rows.at(-1)?.msgId;
  let failedAt = last?.failedAt;
  if (known && failedAt !== known && hasFailed(state)) {
    // Not for long: the messages wait for it. Unread, it is asked again with the next reading.
    const now = await getState(authHeader, { signal, timeoutMs: POLL_INTERVAL_MS }).catch(() => undefined);
    if (hasFailed(now)) failedAt = known;
  }
  const conversation = await readConversation(authHeader, last, state, signal);
  const isStillNewest = failedAt !== undefined && conversation.rows.at(-1)?.msgId === failedAt;
  return isStillNewest ? { ...conversation, failedAt } : conversation;
}
