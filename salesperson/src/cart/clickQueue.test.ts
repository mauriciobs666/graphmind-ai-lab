// The rules for sending cart clicks, docs/plans/cyber-storefront.md §3.2.
import { QueryClient } from '@tanstack/react-query';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { StateResponse } from '../api/endpoints';
import { queryKeys } from '../api/queryKeys';
import type { ParticipantSession } from '../session/types';
import { FakeShop, type ShopAnswer, type ShopRequest } from '../testing/fakeShop';
import { type Intercept, catalogueIn, serveShop } from '../testing/shop';
import { clickQueueOf } from './clickQueue';

const NOT_READY: ShopAnswer = { status: 503, body: { error: 'dependency_unavailable' } };
const TOO_SLOW: ShopAnswer = { status: 504, body: { error: 'dependency_timeout' } };

beforeEach(() => vi.useFakeTimers());

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

/** A visitor with the shop's state on show, as `/state` last gave it. */
function start(intercept?: Intercept) {
  const shop = new FakeShop(catalogueIn);
  const visitor = shop.join('Ada', 'en');
  const { participantId, token, displayName, language, visit } = visitor;
  const session: ParticipantSession = { participantId, token, displayName, language, visit };
  const requests = serveShop(shop, intercept);
  const client = new QueryClient();
  const key = queryKeys.state(participantId);
  const stateNow = () =>
    shop.answer({
      method: 'GET',
      path: '/shop/api/state',
      query: new URLSearchParams(),
      authorization: `Bearer ${participantId}.${token}`,
      body: undefined,
    }).body as StateResponse;
  client.setQueryData(key, stateNow());
  const queue = clickQueueOf(client);
  return {
    shop,
    visitor,
    session,
    client,
    key,
    stateNow,
    queue,
    clicks: () => requests.filter(({ path }) => path === '/shop/api/cart').map(({ body }) => body),
    add: (productId: string, quantity = 1) => queue.add(session, { productId, op: 'add', quantity }),
    shownCart: () =>
      Object.fromEntries(
        client
          .getQueryData<StateResponse>(key)!
          .cart.items.map(({ productId, quantity }) => [productId, quantity]),
      ),
  };
}

const wait = (ms = 0) => vi.advanceTimersByTimeAsync(ms);

const isClickOn = ({ path, body }: ShopRequest, productId?: string) =>
  path === '/shop/api/cart' &&
  (productId === undefined || (body as { productId: string }).productId === productId);

/** A click on `productId` that is `unconfirmed`, and a server that works again. */
async function startUnconfirmed(...productIds: string[]) {
  let isDown = true;
  const given = start((request) => (isDown && isClickOn(request) ? NOT_READY : undefined));
  productIds.forEach((id) => given.add(id));
  await wait(30_000 * productIds.length);
  productIds.forEach((id) => expect(given.queue.stateOf(id)).toBe('unconfirmed'));
  isDown = false;
  return given;
}

describe('a click', () => {
  it('names the product, the change and the conversation on show, and shows the cart answered', async () => {
    const { add, clicks, queue, session, shownCart, visitor } = start();
    session.visit = 'the-one-joined-into'; // before a reset
    add('mouse', 2);
    expect(queue.stateOf('mouse')).toBe('sending');
    await wait();
    expect(clicks()).toEqual([
      { opId: expect.stringMatching(/^[0-9a-f]{32}$/), visit: visitor.visit, productId: 'mouse', op: 'add', quantity: 2 },
    ]);
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(shownCart()).toEqual({ mouse: 2 });

    queue.add(session, { productId: 'mouse', op: 'remove' }); // the whole line
    await wait();
    expect(shownCart()).toEqual({});
  });

  it('waits for the one before it, and has its own opId', async () => {
    let answerFirst = () => {};
    const { add, clicks, shownCart } = start((request, answer) =>
      isClickOn(request, 'mouse')
        ? new Promise((resolve) => (answerFirst = () => resolve(answer())))
        : undefined,
    );
    add('mouse');
    add('speaker');
    await wait(2_000);
    expect(clicks()).toMatchObject([{ productId: 'mouse' }]);
    answerFirst();
    await wait();
    expect(clicks()).toMatchObject([{ productId: 'mouse' }, { productId: 'speaker' }]);
    expect(new Set((clicks() as Array<{ opId: string }>).map(({ opId }) => opId)).size).toBe(2);
    expect(shownCart()).toEqual({ mouse: 1, speaker: 1 });
  });

  it('does nothing while the last one on the product is not settled', async () => {
    const { add, clicks, queue } = await startUnconfirmed('mouse');
    const before = clicks().length;
    add('mouse');
    await wait(1_000);
    expect(clicks()).toHaveLength(before);
    expect(queue.stateOf('mouse')).toBe('unconfirmed');
    queue.retry('mouse');
    add('mouse');
    await wait(1_000);
    expect(clicks()).toHaveLength(before + 1);
  });

  it('is not undone by a /state sent before it', async () => {
    const { add, client, key, shownCart, stateNow } = start();
    const before = stateNow();
    // Like a request the browser can no longer take back.
    const poll = client
      .fetchQuery({
        queryKey: key,
        queryFn: ({ signal }) => {
          void signal;
          return new Promise<StateResponse>((resolve) => setTimeout(resolve, 1_000, before));
        },
      })
      .catch(() => {});
    add('mouse');
    await wait(500);
    expect(shownCart()).toEqual({ mouse: 1 });
    await wait(1_000);
    await poll;
    expect(shownCart()).toEqual({ mouse: 1 });
  });
});

describe('a click without a clear answer', () => {
  it('is repeated unchanged after a lost answer, and counts once', async () => {
    let lost = 0;
    const { add, clicks, queue, shownCart } = start((request, answer) => {
      if (!isClickOn(request) || lost === 2) return undefined;
      lost += 1;
      answer();
      throw new TypeError('Failed to fetch');
    });
    add('mouse', 3);
    await wait(2_000);
    expect(clicks()).toHaveLength(3);
    expect(clicks()[1]).toEqual(clicks()[0]);
    expect(clicks()[2]).toEqual(clicks()[0]);
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(shownCart()).toEqual({ mouse: 3 });
  });

  it.each([
    ['503', NOT_READY],
    ['504', TOO_SLOW],
    ['500', { status: 500, body: null }],
  ])('is repeated after a %s, with growing pauses', async (_, failure) => {
    let failures = 3;
    const { add, clicks, queue, shownCart } = start((request) =>
      isClickOn(request) && failures-- > 0 ? failure : undefined,
    );
    add('mouse');
    for (const [ms, sent] of [
      [0, 1],
      [499, 1],
      [1, 2],
      [999, 2],
      [1, 3],
      [1_999, 3],
    ]) {
      await wait(ms);
      expect(clicks()).toHaveLength(sent);
      expect(queue.stateOf('mouse')).toBe('sending');
    }
    await wait(1);
    expect(clicks()).toHaveLength(4);
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(shownCart()).toEqual({ mouse: 1 });
  });

  it.each<[string, Intercept]>([
    ['refuses the connection', () => Promise.reject(new TypeError('Failed to fetch'))],
    ['never answers', () => new Promise(() => {})],
  ])('is given up within 30 seconds when the server %s', async (_, intercept) => {
    const { add, clicks, queue } = start(intercept);
    add('mouse');
    await wait(15_000);
    expect(queue.stateOf('mouse')).toBe('sending');
    expect(clicks().length).toBeGreaterThan(1);
    await wait(15_000);
    expect(queue.stateOf('mouse')).toBe('unconfirmed');
    const sent = clicks().length;
    await wait(60_000);
    expect(clicks()).toHaveLength(sent);
  });

  it('is sent again, as the same click, by "Try again"', async () => {
    const { clicks, queue, shownCart } = await startUnconfirmed('mouse');
    queue.retry('mouse');
    expect(queue.stateOf('mouse')).toBe('sending');
    await wait();
    expect(clicks().at(-1)).toEqual(clicks()[0]);
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(shownCart()).toEqual({ mouse: 1 });
  });

  it('can no longer be repeated once a later one is counted', async () => {
    const { add, clicks, queue } = await startUnconfirmed('mouse');
    add('speaker');
    await wait();
    expect(queue.stateOf('mouse')).toBe('check-quantity');
    const sent = clicks().length;
    queue.retry('mouse');
    await wait(1_000);
    expect(clicks()).toHaveLength(sent);
    // A new click on the product is a new one.
    add('mouse');
    await wait();
    expect(clicks()).toHaveLength(sent + 1);
    expect(clicks().at(-1)).not.toEqual(clicks()[0]);
    expect(queue.stateOf('mouse')).toBeUndefined();
  });

  it('is not repeated either when "Try again" was waiting behind that later one', async () => {
    const { add, clicks, queue } = await startUnconfirmed('mouse');
    add('speaker');
    queue.retry('mouse');
    await wait(1_000);
    expect(clicks().at(-1)).toMatchObject({ productId: 'speaker' });
    expect(queue.stateOf('mouse')).toBe('check-quantity');
  });

  it('can still be repeated when an earlier one is counted', async () => {
    const { queue } = await startUnconfirmed('mouse', 'speaker');
    queue.retry('mouse');
    await wait();
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(queue.stateOf('speaker')).toBe('unconfirmed');
  });
});

describe('a click that is refused', () => {
  it.each([
    [404, 'unknown_product'],
    [409, 'some_conflict'],
    [422, 'validation_failed'],
  ])('with a %i %s is not repeated', async (status, error) => {
    const { add, clicks, queue } = start((request) =>
      isClickOn(request) ? { status, body: { error } } : undefined,
    );
    add('mouse');
    await wait(5_000);
    expect(clicks()).toHaveLength(1);
    expect(queue.stateOf('mouse')).toBe('refused');
  });

  it('because of a reset is not in the new cart, and has the page read its state again', async () => {
    const { add, clicks, client, key, queue, shop, visitor } = start();
    shop.reset(visitor);
    add('mouse');
    await wait(5_000);
    expect(clicks()).toHaveLength(1);
    expect(queue.stateOf('mouse')).toBe('refused');
    expect(visitor.cart.size).toBe(0);
    expect(client.getQueryState(key)?.isInvalidated).toBe(true);
  });

  it('because the session has ended has /state asked, which ends it for the page', async () => {
    const { add, clicks, client, key, queue, shop } = start();
    shop.resetEveryone();
    add('mouse');
    await wait(5_000);
    expect(clicks()).toHaveLength(1);
    expect(queue.stateOf('mouse')).toBe('refused');
    expect(client.getQueryState(key)?.isInvalidated).toBe(true);
  });
});

it('forgetting what came of a click never drops one that is still open', async () => {
  const { queue, add, visitor } = await startUnconfirmed('mouse');
  queue.forget('mouse');
  expect(queue.stateOf('mouse')).toBe('unconfirmed');
  add('speaker');
  queue.forget('speaker');
  expect(queue.stateOf('speaker')).toBe('sending');
  await wait();
  expect(queue.stateOf('mouse')).toBe('check-quantity');
  queue.forget('mouse');
  expect(queue.stateOf('mouse')).toBeUndefined();
  expect(Object.fromEntries(visitor.cart)).toEqual({ speaker: 1 });
});

describe('a reset', () => {
  it('drops the click on its way and those waiting; no late answer changes the cart', async () => {
    const { add, clicks, queue, shownCart } = start(async (_, answer) => {
      const counted = answer();
      await new Promise((resolve) => setTimeout(resolve, 1_000));
      return counted;
    });
    add('mouse');
    add('speaker');
    await wait(500);
    queue.dropAll();
    await wait(60_000);
    expect(clicks()).toMatchObject([{ productId: 'mouse' }]);
    expect(queue.stateOf('mouse')).toBeUndefined();
    expect(queue.stateOf('speaker')).toBeUndefined();
    expect(shownCart()).toEqual({});
    // The queue goes on afterwards.
    add('keyboard');
    await wait(1_000);
    expect(clicks()).toHaveLength(2);
  });

  it('drops a click between two repeats', async () => {
    const { add, clicks, queue } = start((request) => (isClickOn(request) ? NOT_READY : undefined));
    add('mouse');
    await wait(100);
    queue.dropAll();
    await wait(60_000);
    expect(clicks()).toHaveLength(1);
    expect(queue.stateOf('mouse')).toBeUndefined();
  });

  it('made elsewhere refuses the clicks of the old conversation, whatever their state', async () => {
    const { add, clicks, queue } = await startUnconfirmed('mouse', 'keyboard');
    add('speaker');
    queue.retry('keyboard');
    const sent = clicks().length;
    queue.endOtherVisits('another');
    expect(queue.stateOf('mouse')).toBe('refused');
    expect(queue.stateOf('keyboard')).toBe('refused');
    expect(queue.stateOf('speaker')).toBe('refused');
    await wait(5_000);
    expect(clicks().length).toBeLessThanOrEqual(sent + 1); // the one already on its way
  });

  it('made elsewhere takes back the hint to check a quantity', async () => {
    const { add, queue } = await startUnconfirmed('mouse');
    add('speaker');
    await wait();
    expect(queue.stateOf('mouse')).toBe('check-quantity');
    queue.endOtherVisits('another');
    expect(queue.stateOf('mouse')).toBeUndefined();
  });

  it('leaves the clicks of the conversation it began', async () => {
    const { queue, visitor } = await startUnconfirmed('mouse');
    queue.endOtherVisits(visitor.visit);
    expect(queue.stateOf('mouse')).toBe('unconfirmed');
  });

  it('during a click never puts the old cart on show', async () => {
    let answerClick = () => {};
    const given = start((request, answer) => {
      if (!isClickOn(request)) return undefined;
      const counted = answer();
      return new Promise((resolve) => (answerClick = () => resolve(counted)));
    });
    given.add('mouse');
    await wait();
    given.shop.reset(given.visitor);
    given.client.setQueryData(given.key, given.stateNow());
    answerClick();
    await wait();
    expect(given.shownCart()).toEqual({});
  });
});

describe('a click made right after a reload, before the first /state', () => {
  it('asks for the conversation once and keeps it for every repeat', async () => {
    let failures = 1;
    const { add, client, clicks, key, session, shop, visitor } = start((request) =>
      isClickOn(request) && failures-- > 0 ? NOT_READY : undefined,
    );
    client.removeQueries({ queryKey: key });
    delete session.visit;
    const before = visitor.visit;
    add('mouse');
    await wait(100);
    shop.reset(visitor);
    await wait(5_000);
    expect(clicks()).toMatchObject([{ visit: before }, { visit: before }]);
    expect(visitor.cart.size).toBe(0);
  });
});
