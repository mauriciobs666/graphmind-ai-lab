// Every change a visitor makes to the cart by clicking, sent one after another
// (docs/plans/cyber-storefront.md §3.2). One queue per page load, outside React:
// a click outlives the page it was made on, and the product page and the cart
// page see the same one.
//
// Not TanStack's `useMutation` with a `scope`: its retries stop while the tab is
// in the background, and a waiting mutation cannot be withdrawn.
import type { QueryClient } from '@tanstack/react-query';
import { ApiError } from '../api/client';
import { resolveErrorAction } from '../api/dispatch';
import {
  type CartChange,
  type CartChangeResponse,
  type StateResponse,
  changeCart,
  getState,
} from '../api/endpoints';
import { queryKeys } from '../api/queryKeys';
import { participantAuthHeader } from '../session/storage';
import type { ParticipantSession } from '../session/types';

/** What the last click on a product came to; `undefined` when all is well. */
export type ClickState =
  /** Not answered yet, or waiting for the clicks before it. */
  | 'sending'
  /** Repeated in vain; it may or may not have been counted. */
  | 'unconfirmed'
  /** Was `unconfirmed`, then a later click was answered: the cart shown is the
   * real one, and repeating the old click could change it behind that. */
  | 'check-quantity'
  /** Definitely not counted. */
  | 'refused';

interface Click extends Omit<CartChange, 'visit'> {
  session: ParticipantSession;
  /** The conversation on show when it was made. Unknown only right after a
   * reload, before the first `/state`. */
  visit?: string;
  /** Its place among all clicks; a repeat keeps it. */
  order: number;
  state: ClickState;
}

/** The pauses before each repeat. With the answers in between, all of them fit
 * into the 30 seconds. */
const PAUSES_MS = [500, 1_000, 2_000, 4_000, 8_000, 10_000];
const GIVE_UP_AFTER_MS = 30_000;
/** Longer than the server waits for its database, so its own answer comes first. */
const ATTEMPT_TIMEOUT_MS = 12_000;

/** Not `crypto.randomUUID()`: a phone in the demo opens the shop over plain
 * http, where browsers do not offer it. */
function newOpId(): string {
  return [...crypto.getRandomValues(new Uint8Array(16))]
    .map((byte) => byte.toString(16).padStart(2, '0'))
    .join('');
}

export function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const timer = setTimeout(resolve, ms);
    signal.addEventListener('abort', () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

export class ClickQueue {
  /** The last click on each product, by `productId`. */
  private readonly clicks = new Map<string, Click>();
  private readonly waiting: Click[] = [];
  private current: { click: Click; abort: AbortController } | null = null;
  private count = 0;
  private visitShown: string | undefined;
  private visitEnd = new AbortController();
  private readonly listeners = new Set<() => void>();
  private readonly queryClient: QueryClient;

  constructor(queryClient: QueryClient) {
    this.queryClient = queryClient;
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  /** Aborted when the conversation on show ends: by a reset, from its start on, or with
   * the session. For what goes on beside the clicks and must end with them. */
  get untilReset(): AbortSignal {
    return this.visitEnd.signal;
  }

  /** The products whose last click has a state. */
  productIds(): string[] {
    return [...this.clicks.keys()];
  }

  stateOf(productId: string): ClickState | undefined {
    return this.clicks.get(productId)?.state;
  }

  /** Ignored while the product's last click is not settled. */
  add(session: ParticipantSession, change: Pick<CartChange, 'productId' | 'op' | 'quantity'>): void {
    const last = this.stateOf(change.productId);
    if (last === 'sending' || last === 'unconfirmed') return;
    this.count += 1;
    this.enqueue({
      ...change,
      session,
      visit: this.cachedState(session)?.visit ?? session.visit,
      opId: newOpId(),
      order: this.count,
      state: 'sending',
    });
  }

  /** Sends an unconfirmed click once more: the same one, not a new one. */
  retry(productId: string): void {
    const click = this.clicks.get(productId);
    if (click?.state === 'unconfirmed') this.enqueue(click);
  }

  /** The visitor has seen what came of the last click on the product. Keeps a click
   * whose result is still open. */
  forget(productId: string): void {
    const state = this.stateOf(productId);
    if (state !== 'refused' && state !== 'check-quantity') return;
    this.clicks.delete(productId);
    this.changed();
  }

  /** Waits for the clicks that are on their way, further ones included. False if one of
   * them did not certainly change the cart. */
  async settled(): Promise<boolean> {
    const awaited = new Set<string>();
    for (;;) {
      const open = this.productIds().filter((id) => this.stateOf(id) === 'sending');
      if (open.length === 0) return [...awaited].every((id) => this.stateOf(id) === undefined);
      open.forEach((id) => awaited.add(id));
      await new Promise<void>((resolve) => {
        const stop = this.subscribe(() => {
          stop();
          resolve();
        });
      });
    }
  }

  /** Forgets every click. For the start of a reset, and the end of a session. */
  dropAll(): void {
    this.waiting.length = 0;
    this.current?.abort.abort();
    this.clicks.clear();
    this.endVisit();
    this.changed();
  }

  /** The conversation is now `visit`: a click made in another one can no longer
   * be in the cart. */
  endOtherVisits(visit: string): void {
    if (this.visitShown !== undefined && this.visitShown !== visit) this.endVisit();
    this.visitShown = visit;
    for (const click of this.clicks.values()) {
      click.visit ??= visit;
      if (click.visit === visit) continue;
      if (click.state === 'check-quantity') this.clicks.delete(click.productId);
      else this.settle(click, 'refused');
    }
    this.changed();
  }

  private endVisit(): void {
    this.visitEnd.abort();
    this.visitEnd = new AbortController();
  }

  private enqueue(click: Click): void {
    click.state = 'sending';
    this.clicks.set(click.productId, click);
    this.waiting.push(click);
    this.changed();
    void this.work();
  }

  private async work(): Promise<void> {
    if (this.current) return;
    for (let click = this.waiting.shift(); click; click = this.waiting.shift()) {
      const abort = new AbortController();
      this.current = { click, abort };
      await this.send(click, abort.signal);
      this.current = null;
    }
  }

  private async send(click: Click, signal: AbortSignal): Promise<void> {
    const giveUpAt = Date.now() + GIVE_UP_AFTER_MS;
    for (let attempt = 0; ; attempt += 1) {
      try {
        const cart = await this.sendOnce(click, giveUpAt - Date.now(), signal);
        if (!signal.aborted) await this.showCart(click, cart);
        if (!signal.aborted) this.confirm(click);
        return;
      } catch (error) {
        if (signal.aborted) return;
        if (this.isRefused(click, error)) return;
      }
      const wait = PAUSES_MS[attempt];
      if (wait === undefined || Date.now() + wait >= giveUpAt) break;
      await pause(wait, signal);
      if (signal.aborted) return;
    }
    click.state = 'unconfirmed';
    this.changed();
  }

  private async sendOnce(
    click: Click,
    msLeft: number,
    signal: AbortSignal,
  ): Promise<CartChangeResponse> {
    const auth = participantAuthHeader(click.session);
    const opts = { signal, timeoutMs: Math.min(ATTEMPT_TIMEOUT_MS, msLeft) };
    if (click.visit === undefined) {
      const { visit } = await getState(auth, opts);
      // Kept from then on: read again after a reset, it would put the click into
      // the new cart.
      click.visit ??= visit;
    }
    const { opId, visit, productId, op, quantity } = click;
    return changeCart(auth, { opId, visit, productId, op, quantity }, opts);
  }

  /** Whether `error` is a definite "no". Then the click is settled. */
  private isRefused(click: Click, error: unknown): boolean {
    // A dropped connection, or an answer that is not the shop's, says nothing.
    if (!(error instanceof ApiError)) return false;
    const action = resolveErrorAction('cart', error, 'user');
    if (action.kind === 'clickUnclear') return false;
    this.settle(click, 'refused');
    this.changed();
    const { participantId } = click.session;
    // After a 401 the next `/state` gets one too, and ends the session.
    if (action.kind === 'visitReset' || action.kind === 'clearParticipant') {
      void this.queryClient.invalidateQueries({ queryKey: queryKeys.state(participantId) });
      void this.queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
    }
    return true;
  }

  /** The server counted `click`, and the cart it answered with is on show. */
  private confirm(click: Click): void {
    this.clicks.delete(click.productId);
    for (const older of this.clicks.values()) {
      const isOpen = older.state === 'unconfirmed' || older.state === 'sending';
      if (isOpen && older.order < click.order) this.settle(older, 'check-quantity');
    }
    this.changed();
  }

  /** Ends `click` without another request. */
  private settle(click: Click, state: ClickState): void {
    const place = this.waiting.indexOf(click);
    if (place >= 0) this.waiting.splice(place, 1);
    if (this.current?.click === click) this.current.abort.abort();
    click.state = state;
  }

  private cachedState({ participantId }: ParticipantSession): StateResponse | undefined {
    return this.queryClient.getQueryData<StateResponse>(queryKeys.state(participantId));
  }

  private async showCart({ session, visit }: Click, answer: CartChangeResponse): Promise<void> {
    const { applied: _applied, ...cart } = answer;
    const queryKey = queryKeys.state(session.participantId);
    // A poll sent before the click may still answer with the cart before it.
    await this.queryClient.cancelQueries({ queryKey });
    const shown = this.cachedState(session);
    if (shown && shown.visit === visit) {
      this.queryClient.setQueryData<StateResponse>(queryKey, { ...shown, cart });
    } else {
      void this.queryClient.invalidateQueries({ queryKey });
    }
  }

  private changed(): void {
    for (const listener of this.listeners) listener();
  }
}

const queues = new WeakMap<QueryClient, ClickQueue>();

/** The queue of this page load, which is one `QueryClient`. */
export function clickQueueOf(queryClient: QueryClient): ClickQueue {
  let queue = queues.get(queryClient);
  if (!queue) queues.set(queryClient, (queue = new ClickQueue(queryClient)));
  return queue;
}
