import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { MessageRow, StateResponse } from '../api/endpoints';
import { FakeShop, type FakeVisitor, type ShopRequest } from '../testing/fakeShop';
import { catalogueIn, serveShop } from '../testing/shop';
import { type Conversation, readConversation, readWithFailure, withMessages } from './conversation';

let shop: FakeShop;
let visitor: FakeVisitor;
let requests: ShopRequest[];

beforeEach(() => {
  shop = new FakeShop(catalogueIn);
  visitor = shop.join('Ada', 'en');
  requests = serveShop(shop);
});
afterEach(() => vi.unstubAllGlobals());

const auth = () => `Bearer ${visitor.participantId}.${visitor.token}`;
/** What `/state` says now. */
const state = () => ({
  visit: visitor.visit,
  languageLocked: visitor.messages.some(({ role }) => role === 'user'),
});
const read = (last?: Conversation, said = state()) => readConversation(auth(), last, said);
const texts = ({ rows }: { rows: MessageRow[] }) => rows.map(({ text }) => text);
const sinces = () => requests.map(({ query }) => Number(query.get('since')));
/** The order in which the server answers. */
const byAge = (a: { createdAt: number; msgId: string }, b: { createdAt: number; msgId: string }) =>
  a.createdAt - b.createdAt || (a.msgId < b.msgId ? -1 : 1);

async function readTwice(count: number) {
  for (let i = 0; i < count; i += 1) shop.say(visitor, i % 2 ? 'assistant' : 'user', `message ${i}`);
  return read(await read());
}

describe('after the first message of the visitor', () => {
  it('asks only for the newest part, and adds what is new', async () => {
    const last = await readTwice(450);
    expect(texts(last)).toHaveLength(450);
    requests.length = 0;
    // Older than the part that is read again.
    visitor.messages.slice(0, 440).forEach((message) => (message.createdAt -= 200_000));
    shop.say(visitor, 'assistant', 'news');
    const now = await read(last);
    expect(sinces()).toEqual([last.rows.at(-1)!.createdAt - 60_000]);
    expect(texts(now)).toEqual([...texts(last), 'news']);
  });

  it('misses no message of the same millisecond, nor one with an earlier time', async () => {
    const last = await readTwice(4);
    const newest = visitor.messages.at(-1)!;
    shop.say(visitor, 'assistant', 'same').createdAt = newest.createdAt;
    shop.say(visitor, 'assistant', 'clock set back').createdAt = newest.createdAt - 30_000;
    visitor.messages.sort(byAge);
    expect(texts(await read(last))).toEqual([
      'clock set back',
      'message 0',
      'message 1',
      'message 2',
      'message 3',
      'same',
    ]);
  });

  it('reads whole once more, for an opener that was rewritten just before', async () => {
    shop.say(visitor, 'assistant', 'old total');
    const last = await read();
    visitor.messages[0].text = 'new total';
    shop.say(visitor, 'user', 'yes');
    // Also when `/state` had not been read again yet.
    const stale = { ...state(), languageLocked: false };
    expect(texts(await read(last, stale))).toEqual(['new total', 'yes']);
    expect(texts(await read(last))).toEqual(['new total', 'yes']);
    expect(sinces()).toEqual([0, 0, 0]);
  });

  it('reads whole when `/state` names another conversation than at the last read', async () => {
    shop.say(visitor, 'assistant', 'old total');
    shop.say(visitor, 'assistant', 'more').createdAt += 120_000;
    // The state of before a reset: another visit, and the language was fixed.
    const last = await read(undefined, { visit: 'the one before', languageLocked: true });
    visitor.messages[0].text = 'new total';
    shop.say(visitor, 'user', 'yes').createdAt += 120_000;
    expect(texts(await read(last))).toEqual(['new total', 'more', 'yes']);
  });

  it('starts anew when a reset has ended the conversation', async () => {
    const last = await readTwice(3);
    const before = state();
    shop.reset(visitor);
    expect(texts(await read(last, before))).toEqual([]);
    shop.say(visitor, 'assistant', 'hello again');
    expect(texts(await read(last, before))).toEqual(['hello again']);
    expect(texts(await read(last))).toEqual(['hello again']);
  });
});

it('before the first message of the visitor, sees every new text of the opener', async () => {
  shop.say(visitor, 'assistant', 'one speaker');
  let last = await read();
  for (const text of ['two speakers', 'dois', 'dos']) {
    visitor.messages[0].text = text;
    last = await read(last);
    expect(texts(last)).toEqual([text]);
  }
});

it('a message that comes again with another text, as a checkout answers, is shown with that', () => {
  const opener = { ...shop.say(visitor, 'assistant', 'one speaker'), threadId: 't' };
  expect(withMessages([opener], [{ ...opener, text: 'two speakers' }])).toEqual([
    { ...opener, text: 'two speakers' },
  ]);
});

it('a reset between two pages leaves nothing of the old conversation', async () => {
  for (let i = 0; i < 250; i += 1) shop.say(visitor, 'user', `old ${i}`);
  let reads = 0;
  serveShop(shop, () => {
    reads += 1;
    if (reads === 2) {
      shop.reset(visitor);
      shop.say(visitor, 'assistant', 'hello again');
    }
    return undefined;
  });
  expect(texts(await read())).toEqual(['hello again']);
});

/** The same numbers on every run. */
function randomFrom(seed: number) {
  let x = seed;
  return (below: number) => {
    x = (x * 48271) % 2147483647;
    return x % below;
  };
}

it("is the shop's conversation after any mix of messages, rewritten openers and resets", async () => {
  for (let seed = 1; seed <= 150; seed += 1) {
    shop = new FakeShop(catalogueIn);
    visitor = shop.join('Ada', 'en');
    serveShop(shop);
    const random = randomFrom(seed);
    let last: Conversation | undefined;
    let said = state();
    for (let step = 0; step < 25; step += 1) {
      const what = random(10);
      if (what === 0) shop.reset(visitor);
      else if (what < 5) {
        const before = visitor.messages.at(-1);
        const row = shop.say(visitor, random(3) ? 'assistant' : 'user', `${seed}-${step}`);
        if (before && random(3) === 0) row.createdAt = before.createdAt - random(2) * 20_000;
        visitor.messages.sort(byAge);
      } else if (what < 7 && visitor.messages.length > 0 && !state().languageLocked) {
        visitor.messages[0].text = `rewritten ${step}`;
      } else if (what < 9) said = state();
      else last = await read(last, said); // `said` may be old by now
    }
    last = await read(last, state());
    expect(texts(last), `seed ${seed}`).toEqual(visitor.messages.map(({ text }) => text));
  }
});

/** All of `/state`. */
const shownState = () =>
  shop.answer({
    method: 'GET', path: '/shop/api/state', query: new URLSearchParams(), authorization: auth(), body: undefined,
  }).body as StateResponse;

it('names the message of a failed turn only after what that turn still posted', async () => {
  shop.say(visitor, 'user', 'add a mouse');
  shop.fail(visitor); // a turn before it, as far as the page knows
  const old = shownState();
  const last = await read();
  let hasPosted = false;
  serveShop(shop, ({ path }) => {
    // The turn ends just before `/state` answers.
    if (path === '/shop/api/state' && !hasPosted) {
      hasPosted = true;
      shop.say(visitor, 'assistant', 'Added 1 × Mouse');
    }
    return undefined;
  });
  const first = await readWithFailure(auth(), last, old);
  expect(texts(first)).toEqual(['add a mouse', 'Added 1 × Mouse']);
  expect(first.failedAt).toBeUndefined();
  const second = await readWithFailure(auth(), first, old);
  expect(second.failedAt).toBe(second.rows[1].msgId);
});

it.each([
  ['fails', () => Promise.reject(new TypeError('Failed to fetch'))],
  ['hangs', () => new Promise<never>(() => {})],
])('has the messages also when the second look at `/state` %s, and names nothing', async (_, broken) => {
  shop.say(visitor, 'user', 'add a mouse');
  shop.fail(visitor);
  const last = await read();
  shop.say(visitor, 'assistant', 'from another tab');
  serveShop(shop, ({ path }) => (path === '/shop/api/state' ? broken() : undefined));
  vi.useFakeTimers();
  try {
    const reading = readWithFailure(auth(), last, shownState());
    let conversation: Conversation | undefined;
    void reading.then((read) => (conversation = read));
    await vi.advanceTimersByTimeAsync(2_500);
    expect(conversation && texts(conversation)).toEqual(['add a mouse', 'from another tab']);
    expect(conversation!.failedAt).toBeUndefined();
  } finally {
    vi.useRealTimers();
  }
});
