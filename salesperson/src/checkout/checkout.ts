// The cart's "Checkout": the shop puts the cart and its question into the chat, as the
// agent's message (docs/plans/cyber-storefront.md §3.5). It orders nothing: only the
// visitor's answer in the chat does. One per page load, outside React, because it goes
// on while the visitor moves between pages.
//
// Asking twice is safe: before the visitor's first message the shop rewrites the one it
// has posted, and later it finds the same one again. It is even needed when the first
// time stopped half-way, because a "yes" then orders nothing.
import type { QueryClient } from '@tanstack/react-query';
import type { MessageRow, StateResponse } from '../api/endpoints';
import { checkout, getState } from '../api/endpoints';
import { resolveErrorAction } from '../api/dispatch';
import { POLL_INTERVAL_MS } from '../api/polling';
import { queryKeys } from '../api/queryKeys';
import { type ClickQueue, clickQueueOf, pause } from '../cart/clickQueue';
import { showMessage } from '../chat/useConversation';
import { participantAuthHeader } from '../session/storage';
import type { ParticipantSession } from '../session/types';

/** `undefined` when there is nothing to say; also once the message is in the chat. */
export type CheckoutState =
  /** Waits for the cart clicks that are on their way: the message is about the cart as
   * it is then. */
  | 'changes'
  | 'sending'
  /** Waits for the agent's answer to end. */
  | 'turn'
  /** No usable answer; asked again. */
  | 'repeating'
  /** Over: a change of the cart is not certain. The visitor has to look at it first. */
  | 'unsure'
  /** Over: nothing to order. */
  | 'empty'
  /** Over: the agent had begun another answer. */
  | 'busy'
  /** Over: the shop did not take it. */
  | 'failed';

const RUNNING: readonly (CheckoutState | undefined)[] = ['changes', 'sending', 'turn', 'repeating'];

const PAUSES_MS = [1_000, 3_000];
/** Longer than the server waits for its database, so its own answer comes first. */
const ATTEMPT_TIMEOUT_MS = 12_000;

export class Checkout {
  private current: CheckoutState | undefined;
  private readonly listeners = new Set<() => void>();
  private readonly queryClient: QueryClient;
  private readonly clicks: ClickQueue;

  constructor(queryClient: QueryClient) {
    this.queryClient = queryClient;
    this.clicks = clickQueueOf(queryClient);
    // The change is settled, or the visitor has seen what came of it.
    this.clicks.subscribe(() => {
      if (this.current === 'unsure' && this.clicks.productIds().length === 0) this.set(undefined);
    });
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  readonly state = (): CheckoutState | undefined => this.current;

  /** False if the visitor has to look at the cart first. A second call while one is
   * running changes nothing. */
  start(session: ParticipantSession): boolean {
    if (isRunning(this.current)) return true;
    const visit = this.shown(session)?.visit;
    if (visit === undefined) return false;
    if (this.clicks.productIds().some((id) => this.clicks.stateOf(id) === 'unconfirmed')) {
      this.set('unsure');
      return false;
    }
    const signal = this.clicks.untilReset;
    signal.addEventListener('abort', () => this.set(undefined), { once: true });
    this.set('changes');
    void this.run(session, visit, signal).then((end) => {
      if (!signal.aborted) this.set(end);
    });
    return true;
  }

  /** The visitor goes on; what came of the last checkout is no longer said. */
  forget(): void {
    if (!isRunning(this.current)) this.set(undefined);
  }

  /** Answers with the state it ends in. After every pause it goes on only in the
   * conversation it was started in: the cart of another one is not this cart. */
  private async run(
    session: ParticipantSession,
    visit: string,
    signal: AbortSignal,
  ): Promise<CheckoutState | undefined> {
    if (!(await this.clicks.settled())) return 'unsure';
    const auth = participantAuthHeader(session);
    let hasWaited = false;
    let failures = 0;
    for (;;) {
      if (signal.aborted) return undefined;
      this.set(failures > 0 ? 'repeating' : 'sending');
      let row: MessageRow | undefined;
      try {
        if (failures > 0) {
          const state = await getState(auth, { signal, timeoutMs: ATTEMPT_TIMEOUT_MS });
          if (state.visit !== visit) return undefined;
        }
        row = await checkout(auth, { signal, timeoutMs: ATTEMPT_TIMEOUT_MS });
      } catch (error) {
        if (signal.aborted) return undefined;
        const action = resolveErrorAction('checkout', error as Error, 'user');
        this.readAgain(session);
        switch (action.kind) {
          case 'turnInProgressRetain':
            // Once: after a second answer begun meanwhile, the visitor says when.
            if (hasWaited) return 'busy';
            hasWaited = true;
            this.set('turn');
            if (!(await this.turnIsOver(auth, visit, signal))) return undefined;
            continue;
          case 'cartEmpty':
            return 'empty';
          case 'clearParticipant':
            return undefined; // `/state` gets the same answer, and ends the session
          case 'reread':
            break;
          default:
            return 'failed';
        }
      }
      if (row) {
        await this.show(session, visit, row);
        return undefined;
      }
      if (failures === PAUSES_MS.length) return 'failed';
      this.set('repeating');
      await pause(PAUSES_MS[failures], signal);
      failures += 1;
    }
  }

  /** Waits until the agent has nothing to answer. Asks by itself: the state on show can
   * be older than the refusal. False if there is no such conversation any more. */
  private async turnIsOver(auth: string, visit: string, signal: AbortSignal): Promise<boolean> {
    for (;;) {
      try {
        const state = await getState(auth, { signal });
        if (state.visit !== visit) return false;
        if (state.turn.state === 'idle') return true;
      } catch (error) {
        const action = resolveErrorAction('state', error as Error, 'poll');
        if (signal.aborted || action.kind === 'clearParticipant') return false;
      }
      await pause(POLL_INTERVAL_MS, signal);
      if (signal.aborted) return false;
    }
  }

  private async show(session: ParticipantSession, visit: string, row: MessageRow): Promise<void> {
    // A reset in another tab came first: the message is not of the conversation on show.
    if (this.shown(session)?.visit !== visit) return this.readAgain(session);
    await showMessage(this.queryClient, session.participantId, row);
  }

  private readAgain({ participantId }: ParticipantSession): void {
    void this.queryClient.invalidateQueries({ queryKey: queryKeys.state(participantId) });
    void this.queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
  }

  private shown({ participantId }: ParticipantSession): StateResponse | undefined {
    return this.queryClient.getQueryData<StateResponse>(queryKeys.state(participantId));
  }

  private set(state: CheckoutState | undefined): void {
    this.current = state;
    for (const listener of this.listeners) listener();
  }
}

export function isRunning(state: CheckoutState | undefined): boolean {
  return RUNNING.includes(state);
}

const checkouts = new WeakMap<QueryClient, Checkout>();

/** The checkout of this page load, which is one `QueryClient`. */
export function checkoutOf(queryClient: QueryClient): Checkout {
  let known = checkouts.get(queryClient);
  if (!known) checkouts.set(queryClient, (known = new Checkout(queryClient)));
  return known;
}
