// The rules of the checkout, docs/plans/cyber-storefront.md §3.5. What the visitor sees
// of it is in `src/pages/CartPage.test.tsx`.
import { QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { StateResponse } from '../api/endpoints';
import { queryKeys } from '../api/queryKeys';
import { clickQueueOf } from '../cart/clickQueue';
import type { Conversation } from '../chat/conversation';
import { FakeShop, type ShopAnswer, type ShopRequest } from '../testing/fakeShop';
import { type Intercept, catalogueIn, serveShop } from '../testing/shop';
import { checkoutOf } from './checkout';

const BUSY: ShopAnswer = { status: 409, body: { error: 'turn_in_progress', detail: '' } };
const NOT_READY: ShopAnswer = { status: 503, body: { error: 'dependency_unavailable' } };
const TOO_SLOW: ShopAnswer = { status: 504, body: { error: 'dependency_timeout' } };
const isCheckout = ({ path }: ShopRequest) => path === '/shop/api/checkout';
const isClick = ({ path }: ShopRequest) => path === '/shop/api/cart';
const isState = ({ path }: ShopRequest) => path === '/shop/api/state';

beforeEach(() => vi.useFakeTimers());
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const wait = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

/** A visitor with two mice in the cart. */
function open(intercept?: (shop: FakeShop) => Intercept) {
  const shop = new FakeShop(catalogueIn);
  shop.hasAgent = true;
  const visitor = shop.join('Ada', 'en');
  visitor.cart.set('mouse', 2);
  const { participantId, token, displayName, language, visit } = visitor;
  const session = { participantId, token, displayName, language, visit };
  const requests = serveShop(shop, intercept?.(shop));
  const client = new QueryClient();
  const stateNow = () =>
    shop.answer({
      method: 'GET',
      path: '/shop/api/state',
      query: new URLSearchParams(),
      authorization: `Bearer ${participantId}.${token}`,
      body: undefined,
    }).body as StateResponse;
  const readState = () => void client.setQueryData(queryKeys.state(participantId), stateNow());
  /** As the poll of `StoreLayout` does. */
  const poll = () => {
    readState();
    clicks.endOtherVisits(visitor.visit);
  };
  const clicks = clickQueueOf(client);
  client.setQueryData(queryKeys.messages(participantId), { rows: [], visit, isSettled: false });
  poll();
  const checkout = checkoutOf(client);
  return {
    shop,
    visitor,
    session,
    clicks,
    checkout,
    poll,
    readState,
    start: () => checkout.start(session),
    add: (productId: string) => clicks.add(session, { productId, op: 'add', quantity: 1 }),
    asked: () => requests.filter(isCheckout).length,
    requests,
    inShop: () => visitor.messages.map(({ text }) => text),
    inChat: () =>
      client.getQueryData<Conversation>(queryKeys.messages(participantId))!.rows.map(({ text }) => text),
  };
}

describe('a checkout', () => {
  it('asks once, with the credential, and shows the message', async () => {
    const { start, checkout, asked, inShop, inChat, requests, visitor } = open();
    expect(start()).toBe(true);
    expect(checkout.state()).toBe('changes');
    expect(start()).toBe(true); // a double click
    await wait();
    expect(checkout.state()).toBeUndefined();
    expect(asked()).toBe(1);
    expect(requests.find(isCheckout)?.authorization).toBe(`Bearer ${visitor.participantId}.${visitor.token}`);
    expect(inShop()).toHaveLength(1);
    expect(inShop()[0]).toContain('2 ×');
    expect(inChat()).toEqual(inShop());
  });

  it('waits for the cart clicks, also for one made meanwhile, and is about the cart after them', async () => {
    const { start, checkout, add, asked, inShop } = open((shop) => (request) =>
      isClick(request)
        ? new Promise((resolve) => setTimeout(() => resolve(shop.answer(request)), 700))
        : undefined,
    );
    add('mouse');
    start();
    await wait(300);
    add('speaker');
    await wait(1_000); // the first is answered, the second is not
    expect([checkout.state(), asked()]).toEqual(['changes', 0]);
    await wait(500);
    expect(asked()).toBe(1);
    expect(inShop()[0]).toContain('3 ×');
    expect(inShop()[0]).toContain('speaker');
  });

  it.each([
    ['refused', { status: 404, body: { error: 'unknown_product' } }, 0],
    ['unconfirmed', NOT_READY, 31_000],
  ] as const)('does not ask when a click it waited for is %s', async (result, answer, ms) => {
    const { start, checkout, clicks, add, asked } = open(() => (request) =>
      isClick(request) ? answer : undefined,
    );
    add('mouse');
    start();
    await wait(ms);
    expect(clicks.stateOf('mouse')).toBe(result);
    expect([checkout.state(), asked()]).toEqual(['unsure', 0]);
  });

  it('does not begin while an earlier change is unconfirmed; that is said until it is settled', async () => {
    let isDown = true;
    const { start, checkout, clicks, add, asked } = open(() => (request) =>
      isDown && isClick(request) ? NOT_READY : undefined,
    );
    add('mouse');
    await wait(31_000);
    expect(start()).toBe(false);
    expect([checkout.state(), asked()]).toEqual(['unsure', 0]);
    isDown = false;
    clicks.retry('mouse');
    await wait();
    expect(checkout.state()).toBeUndefined();
    expect(asked()).toBe(0); // the visitor says when
  });

  it('begins although an earlier change was refused: the cart is certain', async () => {
    const { start, clicks, add, asked } = open(() => (request) =>
      isClick(request) ? { status: 404, body: { error: 'unknown_product' } } : undefined,
    );
    add('mouse');
    await wait();
    expect(clicks.stateOf('mouse')).toBe('refused');
    expect(start()).toBe(true);
    await wait();
    expect(asked()).toBe(1);
  });
});

describe('while the agent answers', () => {
  it('waits for the end of the turn, then asks once more', async () => {
    const { start, checkout, visitor, shop, asked, inChat } = open();
    shop.say(visitor, 'user', 'hi');
    visitor.turn = 'thinking';
    start();
    await wait(7_000);
    expect([checkout.state(), asked()]).toEqual(['turn', 1]);
    shop.reply(visitor, 'hello');
    await wait(2_000);
    expect([checkout.state(), asked()]).toEqual([undefined, 2]);
    expect(inChat().at(-1)).toContain('2 ×');
  });

  it('goes on waiting when the state cannot be read', async () => {
    let isDown = false;
    const { start, checkout, visitor, shop, asked } = open(() => (request) =>
      isDown && isState(request) ? NOT_READY : undefined,
    );
    visitor.turn = 'queued';
    start();
    await wait();
    isDown = true;
    shop.reply(visitor, 'hello');
    await wait(5_000);
    expect([checkout.state(), asked()]).toEqual(['turn', 1]);
    isDown = false;
    await wait(2_000);
    expect(asked()).toBe(2);
  });

  it('gives up when another answer has begun by then', async () => {
    const { start, checkout, asked } = open(() => (request) =>
      isCheckout(request) ? BUSY : undefined,
    );
    start();
    await wait(60_000);
    expect([checkout.state(), asked()]).toEqual(['busy', 2]);
  });
});

describe('without a usable answer', () => {
  it.each([
    ['503', () => NOT_READY],
    ['504', () => TOO_SLOW],
    ['a lost connection', () => Promise.reject(new TypeError('Failed to fetch'))],
  ])('%s: asks again, and the message is there once', async (_, lose) => {
    let losses = 2;
    const { start, checkout, asked, inShop, inChat } = open((shop) => (request) => {
      if (!isCheckout(request) || losses === 0) return undefined;
      losses -= 1;
      shop.answer(request); // it was carried out all the same
      return lose();
    });
    start();
    await wait(500);
    expect(checkout.state()).toBe('repeating');
    await wait(4_000);
    expect([checkout.state(), asked()]).toEqual([undefined, 3]);
    expect(inShop()).toHaveLength(1);
    expect(inChat()).toEqual(inShop());
  });

  it('says so after three times, and can be started again', async () => {
    let isDown = true;
    const { start, checkout, asked } = open(() => (request) =>
      isDown && isCheckout(request) ? NOT_READY : undefined,
    );
    start();
    await wait(60_000);
    expect([checkout.state(), asked()]).toEqual(['failed', 3]);
    isDown = false;
    start();
    await wait();
    expect([checkout.state(), asked()]).toEqual([undefined, 4]);
  });

  it('does not repeat an answer that will not change', async () => {
    const { start, checkout, asked } = open(() => (request) =>
      isCheckout(request) ? { status: 503, body: { error: 'demo_not_seeded' } } : undefined,
    );
    start();
    await wait(60_000);
    expect([checkout.state(), asked()]).toEqual(['failed', 1]);
  });

  it('an empty cart is said, until the visitor goes on', async () => {
    const { start, checkout, visitor, asked } = open();
    visitor.cart.clear(); // ordered in another tab
    start();
    await wait(10_000);
    expect([checkout.state(), asked()]).toEqual(['empty', 1]);
    checkout.forget();
    expect(checkout.state()).toBeUndefined();
  });
});

describe('a reset ends it', () => {
  it.each(['here', 'in another tab'])('%s, while it waits for a click', async (where) => {
    const { start, checkout, clicks, add, shop, visitor, poll, asked } = open((shop) => (request) =>
      isClick(request)
        ? new Promise((resolve) => setTimeout(() => resolve(shop.answer(request)), 700))
        : undefined,
    );
    add('mouse');
    start();
    await wait(100);
    shop.reset(visitor);
    visitor.cart.set('mouse', 1); // already something in the new cart
    if (where === 'here') clicks.dropAll(); // the new state is not read yet
    else poll();
    expect(checkout.state()).toBeUndefined();
    await wait(60_000);
    expect(asked()).toBe(0);
  });

  it('while it waits for the agent, also before the page knows of the reset', async () => {
    const { start, checkout, shop, visitor, asked, inShop } = open();
    visitor.turn = 'thinking';
    start();
    await wait();
    shop.reset(visitor);
    visitor.cart.set('mouse', 1);
    await wait(60_000);
    expect([checkout.state(), asked(), inShop()]).toEqual([undefined, 1, []]);
  });

  it('before it asks again, also before the page knows of the reset', async () => {
    const { start, checkout, shop, visitor, asked, inShop } = open(() => (request) =>
      isCheckout(request) ? NOT_READY : undefined,
    );
    start();
    await wait();
    shop.reset(visitor);
    visitor.cart.set('mouse', 1);
    await wait(60_000);
    expect([checkout.state(), asked(), inShop()]).toEqual([undefined, 1, []]);
  });

  it.each([
    ['', 'poll'],
    [', also just after the new state is read', 'readState'],
  ] as const)('while the answer is on its way: the old message is not shown%s', async (_, read) => {
    const { start, checkout, shop, visitor, inChat, ...rest } = open((shop) => (request) => {
      if (!isCheckout(request)) return undefined;
      const answer = shop.answer(request);
      return new Promise((resolve) => setTimeout(() => resolve(answer), 700));
    });
    start();
    await wait(100);
    shop.reset(visitor);
    rest[read]();
    await wait(60_000);
    expect(checkout.state()).toBeUndefined();
    expect(inChat()).toEqual([]);
  });

  it('and the next one can be started at once', async () => {
    const { start, checkout, shop, visitor, poll, asked, inShop } = open();
    visitor.turn = 'thinking';
    start();
    await wait();
    shop.reset(visitor);
    visitor.cart.set('mouse', 5);
    poll();
    start();
    await wait();
    expect([checkout.state(), asked()]).toEqual([undefined, 2]);
    expect(inShop()[0]).toContain('5 ×');
  });
});
