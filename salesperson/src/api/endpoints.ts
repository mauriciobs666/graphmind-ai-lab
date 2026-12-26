// The `/shop/api` routes (docs/plans/salesperson-ui.md §5.2;
// docs/plans/cyber-storefront.md §3.3), typed. The public catalogue is in
// `./catalogue`.
// One function per route, aggregated as `apiClient` — the third symbol S12a's
// row names alongside `useSession()`/`useShopState()`. No route here decides
// what a failure means; that is `./dispatch`'s job against the `ApiError`
// these throw.
import { ApiError, type ApiFetchOptions, apiFetch } from './client';

const API_PREFIX = '/shop/api';

export interface HealthResponse {
  status: string;
  storefrontEnabled: boolean;
  locales: string[];
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiFetch<HealthResponse>({
    method: 'GET',
    path: `${API_PREFIX}/health`,
    credential: 'none',
    signal,
  });
}

export interface JoinRequest {
  displayName: string;
  language: string;
}

export interface JoinResponse {
  participantId: string;
  token: string;
  displayName: string;
  language: string;
  /** Names the conversation; see `StateResponse.visit`. */
  visit: string;
}

export function joinSession(body: JoinRequest, signal?: AbortSignal): Promise<JoinResponse> {
  return apiFetch<JoinResponse>({
    method: 'POST',
    path: `${API_PREFIX}/session`,
    credential: 'none',
    body,
    signal,
  });
}

export type TurnPhase = 'idle' | 'queued' | 'thinking';

export interface TurnBlock {
  state: TurnPhase;
  queuePosition: number;
  lastTurn: 'failed' | null;
}

export interface CartItem {
  productId: string;
  name: string;
  quantity: number;
  /** DEF-2: named `price`, not `unitPrice` — matches the server's actual
   * `/shop/api/state` `cart.items[]` shape (`falkor-chat/server/falkorchat/
   * services.py`'s `_priced_cart_lines`/`get_cart`). `OrderBlock.lines`'
   * frozen order lines are a *separate* server shape that does use
   * `unitPrice` (`place_order`'s `order_lines`) — do not conflate the two. */
  price: number;
  lineTotal: number;
}

/** The three amounts of a cart or an order, computed by the server. */
interface Totals {
  subtotal: number;
  shipping: number;
  total: number;
}

export interface CartBlock extends Totals {
  items: CartItem[];
}

export interface OrderBlock extends Totals {
  orderId: string;
  status: string;
  lines: unknown[];
}

export interface StateResponse {
  profile: { name: string; deliveryAddress: string | null };
  cart: CartBlock;
  order: OrderBlock | null;
  turn: TurnBlock;
  language: string;
  /** From the visitor's first message until a reset. */
  languageLocked: boolean;
  /** Names the conversation: a reset gives another one. A cart click sends back
   * the one it was made in, so it cannot end up in the cart after a reset. */
  visit: string;
}

function participantGet<T>(
  path: string,
  authHeader: string,
  opts: Pick<ApiFetchOptions, 'query' | 'signal' | 'timeoutMs'> = {},
): Promise<T> {
  return apiFetch<T>({
    method: 'GET',
    path,
    credential: 'participant',
    authHeader,
    ...opts,
  });
}

export function getState(
  authHeader: string,
  opts: Pick<ApiFetchOptions, 'signal' | 'timeoutMs'> = {},
): Promise<StateResponse> {
  return participantGet<StateResponse>(`${API_PREFIX}/state`, authHeader, opts);
}

export interface MessageRow {
  msgId: string;
  threadId: string;
  authorId: string;
  text: string;
  role: string;
  createdAt: number;
  /** Only in the answers of `POST /messages` and `POST /checkout`. */
  mentions?: string[];
}

/** The most messages one `GET /messages` answers with. */
const MESSAGE_PAGE = 200;

/** The whole conversation, oldest first. The server answers with the oldest
 * messages after `since`, so a long one takes several requests. Always from the
 * start: a language change or a checkout rewrites the first message and leaves
 * its `createdAt` as it was. */
export async function getMessages(authHeader: string, signal?: AbortSignal): Promise<MessageRow[]> {
  const rows = new Map<string, MessageRow>();
  let since = 0;
  for (;;) {
    const page = await participantGet<MessageRow[]>(`${API_PREFIX}/messages`, authHeader, {
      query: { since, limit: MESSAGE_PAGE },
      signal,
    });
    const known = rows.size;
    for (const row of page) rows.set(row.msgId, row);
    if (page.length < MESSAGE_PAGE || rows.size === known) return [...rows.values()];
    // `since` leaves out its own millisecond, in which more messages may lie.
    since = page[page.length - 1].createdAt - 1;
  }
}

export function postMessage(
  authHeader: string,
  text: string,
  signal?: AbortSignal,
): Promise<MessageRow> {
  return apiFetch<MessageRow>({
    method: 'POST',
    path: `${API_PREFIX}/messages`,
    credential: 'participant',
    authHeader,
    body: { text },
    signal,
  });
}

export interface CartChange {
  /** The same one on every repeat: the server counts it once. */
  opId: string;
  visit: string;
  productId: string;
  op: 'add' | 'remove';
  /** 1 to 20. Left out, `add` adds one and `remove` takes the whole line. */
  quantity?: number;
}

/** The cart after the change. `applied` is false for a repeat. */
export type CartChangeResponse = CartBlock & { applied: boolean };

export function changeCart(
  authHeader: string,
  change: CartChange,
  opts: Pick<ApiFetchOptions, 'signal' | 'timeoutMs'> = {},
): Promise<CartChangeResponse> {
  return apiFetch<CartChangeResponse>({
    method: 'POST',
    path: `${API_PREFIX}/cart`,
    credential: 'participant',
    authHeader,
    body: change,
    ...opts,
  });
}

export interface LanguageResponse {
  language: string;
  languageLocked: boolean;
}

export function putLanguage(
  authHeader: string,
  language: string,
  signal?: AbortSignal,
): Promise<LanguageResponse> {
  return apiFetch<LanguageResponse>({
    method: 'PUT',
    path: `${API_PREFIX}/language`,
    credential: 'participant',
    authHeader,
    body: { language },
    signal,
  });
}

/** Has the shop post the order and its question; answers with that message. */
export function checkout(authHeader: string, signal?: AbortSignal): Promise<MessageRow> {
  return apiFetch<MessageRow>({
    method: 'POST',
    path: `${API_PREFIX}/checkout`,
    credential: 'participant',
    authHeader,
    signal,
  });
}

/** An entry of the old catalogue panel; goes with it. */
export interface CatalogEntry {
  productId: string;
  name: string;
  category: string;
  price: number;
  imageUrl: string | null;
}

export function getCatalog(authHeader: string, signal?: AbortSignal): Promise<CatalogEntry[]> {
  return participantGet<CatalogEntry[]>(`${API_PREFIX}/catalog`, authHeader, { signal });
}

export type OrderTransition = 'fulfill' | 'deliver' | 'cancel';

export interface AdvanceOrderResponse {
  orderId: string;
  status: string;
}

export function advanceOrder(
  authHeader: string,
  transition: OrderTransition,
  signal?: AbortSignal,
): Promise<AdvanceOrderResponse> {
  return apiFetch<AdvanceOrderResponse>({
    method: 'POST',
    path: `${API_PREFIX}/order/advance`,
    credential: 'participant',
    authHeader,
    body: { transition },
    signal,
  });
}

export interface ResetMineResponse {
  threadId: string;
  language: string;
}

export function resetMine(authHeader: string, signal?: AbortSignal): Promise<ResetMineResponse> {
  return apiFetch<ResetMineResponse>({
    method: 'POST',
    path: `${API_PREFIX}/reset`,
    credential: 'participant',
    authHeader,
    signal,
  });
}

export interface PresenterSessionResponse {
  token: string;
}

export function presenterSession(
  key: string,
  signal?: AbortSignal,
): Promise<PresenterSessionResponse> {
  return apiFetch<PresenterSessionResponse>({
    method: 'POST',
    path: `${API_PREFIX}/presenter/session`,
    credential: 'none',
    body: { key },
    signal,
  });
}

export interface PresenterParticipantRow {
  participantId: string;
  displayName: string;
  language: string;
  joinedAt: number;
}

export function presenterParticipants(
  authHeader: string,
  signal?: AbortSignal,
): Promise<PresenterParticipantRow[]> {
  return apiFetch<PresenterParticipantRow[]>({
    method: 'GET',
    path: `${API_PREFIX}/presenter/participants`,
    credential: 'presenter',
    authHeader,
    signal,
  });
}

// `incomplete`/`unresolved` are a co-varying pair, omitted together and
// present together, never mixed (§5.2's absent-vs-null rule) — typed here so
// S12d can render the partial-sweep case without re-deriving the shape.
export interface PresenterResetAllResponse {
  clearedParticipants: number;
  incomplete?: true;
  unresolved?: string[];
}

export function presenterResetAll(
  authHeader: string,
  signal?: AbortSignal,
): Promise<PresenterResetAllResponse> {
  return apiFetch<PresenterResetAllResponse>({
    method: 'POST',
    path: `${API_PREFIX}/presenter/reset-all`,
    credential: 'presenter',
    authHeader,
    signal,
  });
}

/** One open spending notice. `calls` is `null` for a US$ step (`id` is the
 * step, `"10"`) and the number of calls not dismissed yet for the notice about
 * unknown costs (`id` is `"unknown:<at>"`). A step's `total` is the total when
 * it was reached, not the total now. */
export interface SpendNotice {
  id: string;
  total: number;
  at: number;
  calls: number | null;
}

/** What the shop's paid model calls cost so far, in US dollars. `total` and
 * `unknownCalls` are `null` when the server cannot read its record. */
export interface PresenterSpendResponse {
  counting: boolean;
  total: number | null;
  unknownCalls: number | null;
  notices: SpendNotice[];
}

const isAmount = (value: unknown) => value === null || typeof value === 'number';

function isSpendAnswer(answer: PresenterSpendResponse | null | undefined): boolean {
  return (
    typeof answer?.counting === 'boolean' &&
    isAmount(answer.total) &&
    isAmount(answer.unknownCalls) &&
    Array.isArray(answer.notices) &&
    answer.notices.every(
      (notice: SpendNotice | null) =>
        typeof notice?.id === 'string' &&
        isAmount(notice.calls) &&
        // Without `calls` it is a US$ step, and its `id` is the amount.
        (notice.calls !== null || /^\d+(\.\d+)?$/.test(notice.id)),
    )
  );
}

/** An answer of another shape (an older server, a proxy page) becomes a failed
 * call, so it can never break the presenter page while rendering. */
async function spendFetch(
  method: 'GET' | 'POST',
  path: string,
  opts: Pick<ApiFetchOptions, 'authHeader' | 'body' | 'signal'>,
): Promise<PresenterSpendResponse> {
  const answer = await apiFetch<PresenterSpendResponse>({
    method,
    path,
    credential: 'presenter',
    ...opts,
  });
  if (!isSpendAnswer(answer)) {
    throw new ApiError({ status: 200, body: null, method, path, credential: 'presenter' });
  }
  return answer;
}

export function presenterSpend(
  authHeader: string,
  signal?: AbortSignal,
): Promise<PresenterSpendResponse> {
  return spendFetch('GET', `${API_PREFIX}/presenter/spend`, { authHeader, signal });
}

/** Dismisses the notice with this `id` everywhere; answers what is left. */
export function presenterSpendAck(
  authHeader: string,
  id: string,
  signal?: AbortSignal,
): Promise<PresenterSpendResponse> {
  return spendFetch('POST', `${API_PREFIX}/presenter/spend/ack`, {
    authHeader,
    body: { id },
    signal,
  });
}

export const apiClient = {
  getHealth,
  joinSession,
  getState,
  getMessages,
  postMessage,
  changeCart,
  putLanguage,
  checkout,
  getCatalog,
  advanceOrder,
  resetMine,
  presenterSession,
  presenterParticipants,
  presenterResetAll,
  presenterSpend,
  presenterSpendAck,
};
