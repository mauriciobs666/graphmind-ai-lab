// The chat in the real pages, over a shop in memory. Where things are on the screen
// and how the list scrolls is in `tests/e2e/chat.spec.ts`.
import { act, cleanup, configure, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { queryKeys } from '../api/queryKeys';
import i18n from '../i18n/config';
import { loadParticipantSession, saveParticipantSession } from '../session/storage';
import { FakeShop, type FakeVisitor, type ShopRequest, VISIT_RESET } from '../testing/fakeShop';
import { type Intercept, catalogueIn, renderShop, serveShop } from '../testing/shop';
import { Transcript } from './Transcript';

configure({ asyncUtilTimeout: 10_000 }); // for a busy machine

const TIMES = vi.hoisted(() => ({ poll: 60 }));
vi.mock('../api/polling', () => ({
  get POLL_INTERVAL_MS() {
    return TIMES.poll;
  },
}));

beforeEach(() => {
  TIMES.poll = 60;
  window.localStorage.clear();
  window.sessionStorage.clear();
});
afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  window.dispatchEvent(new Event('online'));
  await i18n.changeLanguage('en');
});

const isPost = ({ method, path }: ShopRequest) => method === 'POST' && path === '/shop/api/messages';
const isRead = ({ method, path }: ShopRequest) => method === 'GET' && path === '/shop/api/messages';
const isState = ({ path }: ShopRequest) => path === '/shop/api/state';

interface Situation {
  /** What the shop and its one visitor went through before. */
  before?: (shop: FakeShop, visitor: FakeVisitor) => unknown;
  intercept?: (shop: FakeShop, visitor: FakeVisitor) => Intercept;
  hasAgent?: boolean;
  path?: string;
  language?: string;
}

/** A visitor with a name, in front of the open chat. */
async function openChat({
  before,
  intercept,
  hasAgent = true,
  path = '/',
  language = 'en',
}: Situation = {}) {
  const shop = new FakeShop(catalogueIn);
  shop.hasAgent = hasAgent;
  const visitor = shop.join('Ada', language);
  before?.(shop, visitor);
  const { participantId, token, displayName } = visitor;
  saveParticipantSession({ participantId, token, displayName, language });
  await i18n.changeLanguage(language);
  const requests = serveShop(shop, intercept?.(shop, visitor));
  const app = renderShop(path);
  await app.user.click(screen.getByRole('button', { name: 'Chat' }));
  await screen.findByRole('log');
  return { shop, visitor, requests, ...app };
}

const log = () => screen.getByRole('log');
const items = () => within(log()).getAllByRole('listitem');
/** The messages as shown, with who says them. */
const shown = () =>
  items().map((item) => `${item.children[0].textContent} ${item.querySelector('p')!.textContent}`);
const field = () => screen.getByRole<HTMLTextAreaElement>('textbox');
const sendButton = () => screen.getByRole('button', { name: 'Send' });
const status = () => within(screen.getByRole('complementary', { name: /^Chat/ })).getByRole('status');
const GREETING = 'Salesperson: Welcome to Synthwire, Ada. Ask me about any product.';
const NOT_READY = 'Your message was not sent, because the chat was not ready yet.';
const lostConnection = () => Promise.reject(new TypeError('Failed to fetch'));

describe('the conversation', () => {
  it("begins with the shop's greeting, and goes back and forth in order", async () => {
    const { shop, visitor, user, requests } = await openChat();
    expect(shown()).toEqual([GREETING]);
    await user.type(field(), '  a mouse, please {Enter}');
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: a mouse, please']));
    expect(field()).toHaveValue('');
    expect(field()).toHaveFocus();
    expect(status()).toHaveTextContent('The salesperson is answering');
    shop.reply(visitor, 'Which one?');
    await waitFor(() =>
      expect(shown()).toEqual([GREETING, 'You: a mouse, please', 'Salesperson: Which one?']),
    );
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
    expect(requests.filter(isPost).map(({ body }) => body)).toEqual([{ text: 'a mouse, please' }]);
  });

  it("begins with the agent's own first message when there is one", async () => {
    await openChat({ before: (shop, visitor) => shop.say(visitor, 'assistant', 'Your cart: …') });
    expect(shown()).toEqual(['Salesperson: Your cart: …']);
  });

  it('has the messages after the 50th, and those of the same time once each', async () => {
    const { shop, visitor } = await openChat({
      before: (shop, visitor) => {
        for (let i = 0; i < 230; i += 1) shop.say(visitor, i % 2 ? 'assistant' : 'user', `m${i}`);
        visitor.messages[200].createdAt = visitor.messages[199].createdAt;
      },
    });
    const inShop = () =>
      visitor.messages.map(({ role, text }) => `${role === 'user' ? 'You' : 'Salesperson'}: ${text}`);
    expect(shown().slice(1)).toEqual(inShop());
    const newest = visitor.messages.at(-1)!;
    // Its id sorts after the other's, as the shop orders two of the same time.
    Object.assign(shop.say(visitor, 'assistant', 'one more'), {
      createdAt: newest.createdAt,
      msgId: `${newest.msgId}-2`,
    });
    await waitFor(() => expect(shown()).toHaveLength(232));
    expect(shown().slice(1)).toEqual(inShop());
  });

  it('is read whole only while its opener can change, then only its newest part', async () => {
    const { shop, visitor, requests, user } = await openChat({
      before: (shop, visitor) => shop.say(visitor, 'assistant', 'one speaker'),
    });
    const sinces = () => requests.filter(isRead).map(({ query }) => Number(query.get('since')));
    visitor.messages[0].text = 'two speakers';
    await waitFor(() => expect(shown()).toEqual(['Salesperson: two speakers']));
    expect(new Set(sinces())).toEqual(new Set([0]));

    await user.type(field(), 'yes{Enter}');
    await waitFor(() => expect(shown()).toHaveLength(2));
    shop.reply(visitor, 'Done');
    await waitFor(() => expect(shown()).toHaveLength(3));
    await waitFor(() => expect(sinces().at(-1)).toBeGreaterThan(0));
    requests.length = 0;
    await waitFor(() => expect(sinces().length).toBeGreaterThan(5));
    expect(Math.min(...sinces())).toBeGreaterThan(0);

    // Another conversation, made in another tab.
    shop.reset(visitor);
    await waitFor(() => expect(shown()).toEqual([GREETING]));
    shop.say(visitor, 'assistant', 'hello again');
    await waitFor(() => expect(shown()).toEqual(['Salesperson: hello again']));
  });

  it('shows the translated opener right after the language was changed', async () => {
    TIMES.poll = 600_000; // no poll comes to help
    const { user } = await openChat({
      before: (shop, visitor) => {
        visitor.cart.set('mouse', 1);
        shop.say(visitor, 'assistant', 'Your cart:');
      },
    });
    await user.selectOptions(screen.getByRole('combobox', { name: 'Language' }), 'es');
    await waitFor(() => expect(shown()[0]).toMatch(/^Vendedor: Vamos a completar tu pedido\.\n\nTu carrito:\n- 1 × mouse: \$10\.00\n/));
  });

  it('is read as soon as the turn has ended, not at the next poll', async () => {
    TIMES.poll = 600_000;
    const { shop, visitor, user, queryClient } = await openChat();
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    shop.reply(visitor, 'here I am');
    void queryClient.invalidateQueries({ queryKey: queryKeys.state(visitor.participantId) });
    await screen.findByText('here I am');
  });

  it('that a reset has ended is gone at once, before the new one is here', async () => {
    let isSlow = false;
    let release = () => {};
    const { shop, visitor, user, requests, queryClient } = await openChat({
      before: (shop, visitor) => shop.say(visitor, 'assistant', 'Shall I place this order?'),
      intercept: () => (request) =>
        isSlow && isRead(request)
          ? new Promise((resolve) => (release = () => resolve(undefined)))
          : undefined,
    });
    TIMES.poll = 600_000; // once the running poll is over, none comes to help
    isSlow = true;
    shop.reset(visitor);
    shop.say(visitor, 'assistant', 'hello again');
    void queryClient.invalidateQueries({ queryKey: queryKeys.state(visitor.participantId) });
    await waitFor(() => expect(screen.queryByText('Shall I place this order?')).toBeNull());
    expect(screen.getByText('Loading the conversation…')).toBeVisible();
    await user.type(field(), 'yes{Enter}'); // meant for what is not there any more
    expect(requests.filter(isPost)).toHaveLength(0);
    isSlow = false;
    await act(async () => release());
    await waitFor(() => expect(shown()).toEqual(['Salesperson: hello again']));
  });

  it('is not read while the chat is closed, and is up to date when it opens again', async () => {
    const { user, requests, shop, visitor } = await openChat();
    await user.click(screen.getByRole('button', { name: 'Close chat' }));
    requests.length = 0;
    await waitFor(() => expect(requests.filter(isState).length).toBeGreaterThan(5));
    expect(requests.filter(isRead)).toEqual([]);
    shop.say(visitor, 'assistant', 'while you were away');
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    await screen.findByText('while you were away');
  });

  it('shows markup as the text it is, and keeps line breaks', async () => {
    const text = 'Your cart:\n- 1 × <b>mouse</b>\n\n<img src=x onerror=alert(1)>';
    await openChat({ before: (shop, visitor) => shop.say(visitor, 'assistant', text) });
    const message = items()[0].querySelector('p')!;
    expect(message.textContent).toBe(text);
    expect(message.children).toHaveLength(0);
  });

  it('ends with the session, and the next visitor has another one', async () => {
    const { shop, visitor, user, router } = await openChat({ path: '/profile' });
    shop.say(visitor, 'assistant', 'only for Ada');
    await screen.findByText('only for Ada');
    await user.type(field(), 'half a mess');
    shop.resetEveryone();
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    await waitFor(() => expect(screen.queryByRole('log')).toBeNull());
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    await user.type(await screen.findByRole('textbox', { name: 'Your name' }), 'Eva{Enter}');
    await screen.findByRole('log');
    expect(shown()).toEqual([GREETING.replace('Ada', 'Eva')]);
    expect(field()).toHaveValue('');
  });

  it("does not keep one visitor's text for another who begins in another tab", async () => {
    const { shop, user } = await openChat();
    await user.type(field(), 'my address is');
    const { participantId, token, displayName, language } = shop.join('Eva', 'en');
    saveParticipantSession({ participantId, token, displayName, language });
    act(() => void window.dispatchEvent(new StorageEvent('storage', { key: 'salesperson.participant' })));
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    await waitFor(() => expect(shown()).toEqual([GREETING.replace('Ada', 'Eva')]));
    expect(field()).toHaveValue('');
  });

  it('that cannot be read is tried again, and nothing is sent until it is known', async () => {
    let isDown = true;
    const shop = new FakeShop(catalogueIn);
    const { participantId, token, displayName, language } = shop.join('Ada', 'en');
    saveParticipantSession({ participantId, token, displayName, language });
    const requests = serveShop(shop, (request) =>
      isDown && isRead(request) ? { status: 503, body: { error: 'graph_unavailable' } } : undefined,
    );
    const { user } = renderShop('/');
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    await waitFor(() => expect(status()).toHaveTextContent('No connection to the shop. Trying again…'));
    await user.type(field(), 'hi{Enter}');
    expect(field()).toHaveValue('hi');
    expect(requests.filter(isPost)).toHaveLength(0);
    isDown = false;
    await screen.findByRole('log');
    await waitFor(() => expect(status()).not.toHaveTextContent('No connection'));
    expect(status()).toHaveTextContent(NOT_READY);
    expect(requests.filter(isPost)).toHaveLength(0);
    isDown = true;
    await waitFor(() => expect(status()).toHaveTextContent('No connection to the shop. Trying again…'));
    expect(shown()).toEqual([GREETING]);
  });
});

describe('a screen reader', () => {
  const row = {
    msgId: 'm',
    threadId: 't',
    authorId: 'a',
    text: 'old answer',
    role: 'assistant',
    createdAt: 1,
  };

  it('does not hear what was there on opening', () => {
    const html = renderToStaticMarkup(<Transcript rows={[row]} greeting={null} isOpen />);
    expect(html).toContain('old answer');
    expect(html).toContain('aria-live="off"');
  });

  it('hears what comes afterwards, from one place', async () => {
    const { shop, visitor } = await openChat({
      before: (shop, visitor) => shop.say(visitor, 'user', 'hi'),
    });
    await waitFor(() => expect(log()).toHaveAttribute('aria-live', 'polite'));
    const nodes = items();
    shop.say(visitor, 'assistant', 'new answer');
    const answer = await screen.findByText('new answer'); // throws if there are two
    expect(answer.closest('[role=log]')).toBe(log());
    // Nothing is taken out and put in again, which would be read again.
    const now = items();
    nodes.forEach((node, i) => expect(now[i]).toBe(node));
  });
});

describe('sending', () => {
  it('Enter sends; Shift+Enter does not, nor an Enter that ends a character', async () => {
    const { requests } = await openChat();
    fireEvent.change(field(), { target: { value: 'ねこ' } });
    // `true`: the key keeps its own effect in the browser.
    const press = (init: object) => fireEvent.keyDown(field(), { key: 'Enter', keyCode: 13, ...init });
    expect(press({ isComposing: true })).toBe(true);
    expect(press({ keyCode: 229 })).toBe(true);
    expect(press({ shiftKey: true })).toBe(true);
    expect(requests.filter(isPost)).toHaveLength(0);
    expect(press({})).toBe(false);
    await screen.findByText('ねこ', { selector: 'p' });
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  // Not sent later by itself: the shop may speak first, and a "yes" to words that the
  // visitor has not seen would order.
  it.each(['Enter', 'Send'])('with %s before the conversation is there says that nothing was sent', async (how) => {
    let release = () => {};
    const shop = new FakeShop(catalogueIn);
    shop.hasAgent = true;
    const visitor = shop.join('Ada', 'en');
    shop.say(visitor, 'assistant', 'Shall I place this order?');
    const { participantId, token, displayName, language } = visitor;
    saveParticipantSession({ participantId, token, displayName, language });
    let isSlow = true;
    const requests = serveShop(shop, (request) =>
      isSlow && isRead(request)
        ? new Promise((resolve) => (release = () => resolve(undefined)))
        : undefined,
    );
    const { user } = renderShop('/');
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    const send = () => (how === 'Enter' ? user.type(field(), '{Enter}') : user.click(sendButton()));
    await send(); // nothing written, nothing to say
    expect(status()).toBeEmptyDOMElement();
    await user.type(field(), 'yes');
    expect(status()).toBeEmptyDOMElement();
    await send();
    expect(status()).toHaveTextContent(NOT_READY);
    expect(field()).toHaveValue('yes');

    isSlow = false;
    await act(async () => release());
    await screen.findByText('Shall I place this order?');
    // It stays until the visitor does something about it.
    await waitFor(() => expect(requests.filter(isRead).length).toBeGreaterThan(3));
    expect(status()).toHaveTextContent(NOT_READY);
    expect(requests.filter(isPost)).toHaveLength(0);
    await user.type(field(), '!');
    expect(status()).toBeEmptyDOMElement();
    await user.type(field(), '{Backspace}');
    expect(status()).toBeEmptyDOMElement();
    await send();
    await screen.findByText('yes', { selector: 'p' });
    expect(status()).not.toHaveTextContent('was not sent');
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  describe('by a new visitor, whose messages come after the first word on the turn', () => {
    /** `/state` answers while the first reading of the messages is on its way. No poll
     * comes to help. */
    function begin(isNextHeld: boolean) {
      TIMES.poll = 600_000;
      let begun = () => {};
      const hasBegun = new Promise<void>((resolve) => (begun = resolve));
      let reads = 0;
      return openChat({
        intercept: () => async (request) => {
          if (isState(request)) await hasBegun;
          if (!isRead(request)) return undefined;
          reads += 1;
          begun();
          if (reads === 1) await new Promise((resolve) => setTimeout(resolve, 300));
          else if (isNextHeld) await new Promise(() => {});
          return undefined;
        },
      });
    }

    it('does not blame an answer that nobody is giving', async () => {
      const { user, requests } = await begin(true);
      await user.type(field(), 'Hello{Enter}');
      expect(status()).toHaveTextContent(NOT_READY);
      expect(status()).not.toHaveTextContent('answering');
      expect(requests.filter(isPost)).toHaveLength(0);
    });

    it('is possible at once, not after the next poll', async () => {
      const { user, requests } = await begin(false);
      await user.type(field(), 'Hello');
      await waitFor(() => expect(sendButton()).toHaveAttribute('aria-disabled', 'false'), { timeout: 3000 });
      await user.keyboard('{Enter}');
      await waitFor(() => expect(requests.filter(isPost)).toHaveLength(1));
    });
  });

  it('sends no empty message, and none twice', async () => {
    let release = () => {};
    const { user, requests } = await openChat({
      intercept: () => (request) =>
        isPost(request)
          ? new Promise((resolve) => (release = () => resolve(undefined)))
          : undefined,
    });
    await user.type(field(), '   {Enter}');
    await user.click(sendButton());
    expect(sendButton()).toHaveAttribute('aria-disabled', 'true');
    expect(requests.filter(isPost)).toHaveLength(0);
    await user.clear(field());
    await user.type(field(), 'yes{Enter}{Enter}');
    await user.click(sendButton());
    expect(status()).toHaveTextContent('Sending…');
    expect(field()).toHaveValue('yes');
    expect(shown()).toEqual([GREETING]); // nothing looks sent before it is
    await act(async () => release());
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  it('sends once for two Enter in one go, before the page is drawn again', async () => {
    const { requests, shop, visitor } = await openChat();
    fireEvent.change(field(), { target: { value: 'yes' } });
    act(() => {
      fireEvent.keyDown(field(), { key: 'Enter' });
      fireEvent.keyDown(field(), { key: 'Enter' });
    });
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
    shop.reply(visitor, 'Order placed');
    await screen.findByText('Order placed');
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  it('has the time of the shop under each message', async () => {
    const { visitor } = await openChat({ before: (shop, v) => shop.say(v, 'user', 'hi') });
    expect(items()[1].querySelector('time')).toHaveAttribute(
      'datetime',
      new Date(visitor.messages[0].createdAt).toISOString(),
    );
  });

  it('is not undone by a /state that was asked before it', async () => {
    TIMES.poll = 600_000;
    let hold: 'old' | 'all' | undefined;
    let releaseOld: (() => void) | undefined;
    const { user, visitor, queryClient } = await openChat({
      before: (shop, visitor) => {
        shop.say(visitor, 'user', 'hi');
        shop.fail(visitor);
      },
      intercept: () => async (request, answer) => {
        if (!isState(request) || !hold) return undefined;
        const given = answer();
        const isOld = hold === 'old';
        await new Promise<void>((resolve) => {
          if (isOld) releaseOld = resolve; // a later one is never answered
        });
        return given;
      },
    });
    await waitFor(() => expect(status()).toHaveTextContent('No answer came'));
    hold = 'old';
    void queryClient.invalidateQueries({ queryKey: queryKeys.state(visitor.participantId) });
    await waitFor(() => expect(releaseOld).toBeDefined());
    hold = 'all';
    await user.type(field(), 'hi again{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    await act(async () => releaseOld!());
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(status()).toHaveTextContent('is answering');
  });

  it('shows a message as soon as the shop has it, before the conversation is read again', async () => {
    let isSent = false;
    const { user } = await openChat({
      intercept: () => (request) => {
        if (isPost(request)) isSent = true;
        return isSent && isRead(request) ? new Promise(() => {}) : undefined;
      },
    });
    await user.type(field(), 'yes{Enter}');
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
    expect(field()).toHaveValue('');
  });

  it('keeps a message that a read from before it does not have, also in the closed chat', async () => {
    TIMES.poll = 600_000;
    let hold: 'old' | 'all' | undefined;
    const waiting: Array<() => void> = [];
    const releaseAll = () => act(async () => waiting.splice(0).forEach((release) => release()));
    const { user, visitor, requests, queryClient } = await openChat({
      intercept: () => async (request, answer) => {
        const isOldRead = isRead(request) && hold === 'old';
        if (!isOldRead && !isPost(request) && !(hold === 'all' && isRead(request))) return undefined;
        const given = isOldRead ? answer() : undefined;
        await new Promise<void>((resolve) => waiting.push(resolve));
        return given;
      },
    });
    const reads = () => requests.filter(isRead).length;
    const before = reads();
    hold = 'old';
    void queryClient.invalidateQueries({ queryKey: queryKeys.messages(visitor.participantId) });
    await waitFor(() => expect(reads()).toBe(before + 1));
    const [releaseRead] = waiting.splice(0);
    await user.type(field(), 'yes{Enter}');
    await waitFor(() => expect(waiting).toHaveLength(1));
    await user.click(screen.getByRole('button', { name: 'Close chat' }));
    await releaseAll();
    await waitFor(() => expect(visitor.messages).toHaveLength(1));
    await waitFor(() => expect(document.querySelector('textarea')).toHaveValue(''));
    await act(async () => releaseRead());
    hold = 'all';
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    expect(shown()).toEqual([GREETING, 'You: yes']);
  });

  it('lets the visitor write on while the agent answers, and send after it', async () => {
    const { user, shop, visitor, requests } = await openChat();
    await user.type(field(), 'one{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    await waitFor(() => expect(field()).toHaveValue(''));
    await user.type(field(), 'two{Enter}');
    expect(field()).toHaveValue('two');
    expect(field()).toHaveFocus();
    expect(requests.filter(isPost)).toHaveLength(1);
    expect(status()).toHaveTextContent(/still answering\. Send it after the answer\.$/);
    shop.reply(visitor, 'yes?');
    await waitFor(() => expect(sendButton()).toHaveAttribute('aria-disabled', 'false'));
    expect(status()).toHaveTextContent(/still answering\. Send it after the answer\.$/);
    await user.keyboard('{Enter}');
    await waitFor(() => expect(requests.filter(isPost)).toHaveLength(2));
    await waitFor(() => expect(status()).not.toHaveTextContent('was not sent'));
  });

  describe('while the answer to the last one is not on the page', () => {
    const NOT_YET = /still answering\. Send it after the answer\.$/;
    const canSend = () => waitFor(() => expect(sendButton()).toHaveAttribute('aria-disabled', 'false'));

    it.each(['end', 'beginning'])('sends no "yes" to it, unread since the %s of its turn, but does when it is there', async (since) => {
      let isSlow = false;
      let release = () => {};
      const { user, shop, visitor, requests } = await openChat({
        intercept: () => (request) =>
          isSlow && isRead(request)
            ? new Promise((resolve) => (release = () => resolve(undefined)))
            : undefined,
      });
      await user.type(field(), 'one');
      await canSend();
      isSlow = since === 'beginning';
      await user.keyboard('{Enter}');
      await waitFor(() => expect(status()).toHaveTextContent('is answering'));
      await waitFor(() => expect(field()).toHaveValue(''));
      isSlow = true;
      shop.reply(visitor, 'Shall I place this order?');
      await waitFor(() => expect(status()).not.toHaveTextContent('is answering'));
      await user.type(field(), 'yes{Enter}');
      expect(shown()).toEqual([GREETING, 'You: one']);
      expect(status()).toHaveTextContent(NOT_YET);
      expect(requests.filter(isPost)).toHaveLength(1);
      isSlow = false;
      await act(async () => release());
      await screen.findByText('Shall I place this order?');
      await canSend();
      await user.keyboard('{Enter}');
      await waitFor(() => expect(requests.filter(isPost)).toHaveLength(2));
    });

    it('does not lock the chat when none came and it could not be read for a while', async () => {
      let isDown = false;
      const { user, shop, visitor, requests } = await openChat({
        intercept: () => (request) => (isDown && isRead(request) ? lostConnection() : undefined),
      });
      await user.type(field(), 'one{Enter}');
      await waitFor(() => expect(status()).toHaveTextContent('is answering'));
      await waitFor(() => expect(field()).toHaveValue(''));
      isDown = true;
      shop.fail(visitor);
      await waitFor(() => expect(status()).toHaveTextContent('No connection'));
      await waitFor(() => expect(status()).not.toHaveTextContent('is answering'));
      await user.type(field(), 'two{Enter}');
      expect(status()).toHaveTextContent('No connection');
      expect(status()).toHaveTextContent(NOT_YET);
      expect(requests.filter(isPost)).toHaveLength(1);
      isDown = false;
      await canSend();
      await user.keyboard('{Enter}');
      await waitFor(() => expect(requests.filter(isPost)).toHaveLength(2));
    });

    it('calls it an answer also when the page was loaded in the middle of its turn', async () => {
      let isSlow = false;
      const { user, shop, visitor } = await openChat({
        before: (shop, visitor) => {
          shop.say(visitor, 'user', 'one');
          visitor.turn = 'thinking';
        },
        intercept: () => (request) => (isSlow && isRead(request) ? new Promise(() => {}) : undefined),
      });
      await waitFor(() => expect(status()).toHaveTextContent('is answering'));
      isSlow = true;
      shop.reply(visitor, 'Shall I place this order?');
      await waitFor(() => expect(status()).not.toHaveTextContent('is answering'));
      await user.type(field(), 'yes{Enter}');
      expect(status()).toHaveTextContent(NOT_YET);
    });

    it('says so, too, when an older turn had failed and this one has as well', async () => {
      let isDown = false;
      const { user, shop, visitor } = await openChat({
        before: (shop, visitor) => {
          shop.say(visitor, 'user', 'one');
          shop.fail(visitor);
        },
        intercept: () => (request) => (isDown && isRead(request) ? lostConnection() : undefined),
      });
      await waitFor(() => expect(status()).toHaveTextContent('No answer came'));
      isDown = true;
      visitor.turn = 'thinking'; // asked in another tab
      await waitFor(() => expect(status()).toHaveTextContent('is answering'));
      shop.fail(visitor);
      await waitFor(() => expect(status()).not.toHaveTextContent('is answering'));
      await user.type(field(), 'two{Enter}');
      expect(status()).toHaveTextContent(NOT_YET);
      expect(status()).not.toHaveTextContent('No answer came');
    });

    // Nothing but the answer to that request says that a turn has begun: no reading comes after it.
    it.each(['lost', 'refused'])('knows it from a request whose answer was %s', async (how) => {
      let isDown = false;
      let hasPosted = false;
      const { user, shop, visitor, requests } = await openChat({
        intercept: (_, visitor) => (request, give) => {
          if (isPost(request) && !hasPosted) {
            hasPosted = true;
            if (how === 'refused') {
              visitor.turn = 'thinking';
              isDown = true;
              return give();
            }
            give();
            return lostConnection();
          }
          if (isPost(request)) return undefined;
          if (isDown) return lostConnection();
          // What finds out about the message is the first to read after it.
          if (hasPosted && isRead(request)) isDown = true;
          return undefined;
        },
      });
      TIMES.poll = 600_000;
      await new Promise((resolve) => setTimeout(resolve, 200)); // the last polls
      await user.type(field(), 'one{Enter}');
      await waitFor(() => expect(isDown).toBe(true));
      await waitFor(() => expect(field()).not.toHaveAttribute('readonly'));
      shop.reply(visitor, 'Shall I place this order?');
      await user.clear(field());
      await user.type(field(), 'yes{Enter}');
      await new Promise((resolve) => setTimeout(resolve, 100));
      expect(requests.filter(isPost)).toHaveLength(1);
      expect(status()).toHaveTextContent(NOT_YET);
    });
  });

  it('that was held back leaves no word about it after the visitor has reset', async () => {
    const { user } = await openChat({ path: '/profile' });
    await user.type(field(), 'one{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    await waitFor(() => expect(field()).toHaveValue(''));
    await user.type(field(), 'two{Enter}');
    expect(status()).toHaveTextContent('still answering');
    await user.click(screen.getByRole('button', { name: 'Reset my session' }));
    const confirm = screen.getByRole('button', { name: 'Yes, reset' });
    await waitFor(() => expect(confirm).toHaveAttribute('aria-disabled', 'false'));
    await user.click(confirm);
    await waitFor(() => expect(shown()).toEqual([GREETING]));
    await waitFor(() => expect(field()).toHaveValue(''));
    expect(status()).toBeEmptyDOMElement();
  });

  it('says the place in the line, 0 too', async () => {
    const { visitor } = await openChat();
    Object.assign(visitor, { turn: 'queued', queuePosition: 2 });
    await waitFor(() => expect(status()).toHaveTextContent('2 people are ahead of you.'));
    visitor.queuePosition = 1;
    await waitFor(() => expect(status()).toHaveTextContent('1 person is ahead of you.'));
    visitor.queuePosition = 0;
    await waitFor(() => expect(status()).toHaveTextContent('You are next in line.'));
  });

  it('says when a text is as long as it can be', async () => {
    await openChat();
    expect(field()).toHaveAttribute('maxlength', '2000');
    fireEvent.change(field(), { target: { value: 'x'.repeat(1999) } });
    expect(status()).toBeEmptyDOMElement();
    fireEvent.change(field(), { target: { value: 'x'.repeat(2000) } });
    expect(status()).toHaveTextContent('A message can have 2000 characters at most.');
  });
});

describe('a message whose sending fails', () => {
  /** "yes" was said and answered before. Now it is sent again and meets `answer`. */
  async function sayYesAgain(
    answer: (shop: FakeShop, visitor: FakeVisitor) => Intercept,
    situation: Situation = {},
  ) {
    const chat = await openChat({
      before: (shop, visitor) => {
        shop.say(visitor, 'user', 'yes');
        shop.say(visitor, 'assistant', 'Shall I place this order?');
      },
      intercept: (shop, visitor) => (request, give) =>
        isPost(request) ? answer(shop, visitor)(request, give) : undefined,
      ...situation,
    });
    await chat.user.type(field(), 'yes{Enter}');
    return chat;
  }
  const yesses = () => shown().filter((line) => line === 'You: yes');

  it.each([
    [500, 'internal'],
    [502, ''],
    [503, 'graph_unavailable'],
    [504, 'post_state_unknown'],
  ])('a %i: the "yes" of before is not taken for the new one', async (code, error) => {
    const { requests } = await sayYesAgain(() => () => ({ status: code, body: { error } }));
    await waitFor(() =>
      expect(status()).toHaveTextContent('Your message was not sent. Please send it again.'),
    );
    expect(yesses()).toHaveLength(1);
    expect(field()).toHaveValue('yes');
    expect(field()).not.toHaveAttribute('readonly');
    expect(requests.filter(isPost)).toHaveLength(1); // never repeated by itself
  });

  it('that arrived although its answer was lost is shown once, and the field is empty', async () => {
    const { shop, visitor, requests } = await sayYesAgain(() => (_, give) => {
      give();
      return lostConnection();
    });
    await waitFor(() => expect(yesses()).toHaveLength(2));
    await waitFor(() => expect(field()).toHaveValue(''));
    expect(status()).toHaveTextContent('is answering');
    shop.reply(visitor, 'Order placed');
    await screen.findByText('Order placed');
    expect(yesses()).toHaveLength(2);
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  it('waits for a slow shop before it says that nothing arrived', async () => {
    let write = (): unknown => undefined;
    const { visitor } = await sayYesAgain((_, visitor) => (_request, give) => {
      write = give;
      visitor.turn = 'thinking'; // booked, not written yet
      return { status: 504, body: null };
    });
    await waitFor(() => expect(status()).toHaveTextContent('Checking whether your message arrived…'));
    await new Promise((resolve) => setTimeout(resolve, 400)); // several readings
    expect(status()).toHaveTextContent('Checking whether your message arrived…');
    expect(field()).toHaveAttribute('readonly');
    visitor.turn = 'idle';
    write();
    await waitFor(() => expect(yesses()).toHaveLength(2));
    await waitFor(() => expect(field()).toHaveValue(''));
  });

  it('is not called lost after a single reading: it may still be on its way', async () => {
    let write: (() => unknown) | undefined;
    let states = 0;
    await sayYesAgain(() => () => ({ status: 504, body: null }), {
      intercept: () => (request, give) => {
        if (isPost(request)) {
          write = give;
          return { status: 504, body: null };
        }
        if (write && isState(request)) states += 1;
        // The first reading of the check is over: now the message reaches the shop.
        if (states === 2 && write) {
          write();
          write = undefined;
        }
        return undefined;
      },
    });
    TIMES.poll = 600;
    await waitFor(() => expect(yesses()).toHaveLength(2));
    await waitFor(() => expect(field()).toHaveValue(''));
    expect(status()).not.toHaveTextContent('was not sent');
  });

  it('that arrives after all, once it was called lost, takes that back', async () => {
    let write = (): unknown => undefined;
    const { requests, shop, visitor } = await sayYesAgain(() => (_, give) => {
      write = give;
      return { status: 504, body: null };
    });
    await waitFor(() => expect(status()).toHaveTextContent('was not sent'));
    await new Promise((resolve) => setTimeout(resolve, 300)); // the earlier "yes" is not it
    expect(status()).toHaveTextContent('was not sent');
    write();
    await waitFor(() => expect(yesses()).toHaveLength(2));
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    expect(status()).not.toHaveTextContent('was not sent');
    expect(field()).toHaveValue('');
    shop.reply(visitor, 'Order placed');
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
    expect(requests.filter(isPost)).toHaveLength(1);
  });

  it('that arrives after all takes back that it was held back, too', async () => {
    const { shop, visitor, user } = await sayYesAgain(() => () => ({ status: 504, body: null }));
    await waitFor(() => expect(status()).toHaveTextContent('Please send it again'));
    visitor.turn = 'thinking';
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    await user.type(field(), '{Enter}');
    expect(status()).toHaveTextContent('still answering');
    shop.say(visitor, 'user', 'yes');
    await waitFor(() => expect(yesses()).toHaveLength(2));
    await waitFor(() => expect(field()).toHaveValue(''));
    expect(status()).not.toHaveTextContent('was not sent');
  });

  it('is not found in another conversation, after it was called lost', async () => {
    const { shop, visitor } = await sayYesAgain(() => () => ({ status: 504, body: null }));
    await waitFor(() => expect(status()).toHaveTextContent('was not sent'));
    shop.reset(visitor);
    shop.say(visitor, 'user', 'yes'); // written in another tab
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(field()).toHaveValue('yes');
  });

  it.each([
    ['lost', 504, null, 'Please send it again'],
    ['busy', 409, 'turn_in_progress', 'the salesperson was still answering'],
    ['refused', 422, 'validation_failed', 'Please change it'],
  ])('is not spoken of after a reset in another tab, with its text kept (%s)', async (_, code, error, text) => {
    const { shop, visitor } = await sayYesAgain(() => () => ({ status: code, body: { error, field: 'text' } }));
    await waitFor(() => expect(status()).toHaveTextContent(text));
    shop.reset(visitor);
    await waitFor(() => expect(shown()).toEqual([GREETING]));
    expect(status()).toBeEmptyDOMElement();
    expect(field()).toHaveValue('yes');
  });

  it('is still said to be lost when another message comes', async () => {
    const { shop, visitor } = await sayYesAgain(() => () => ({ status: 504, body: null }));
    await waitFor(() => expect(status()).toHaveTextContent('was not sent'));
    shop.say(visitor, 'assistant', 'yes'); // the same word, but not the visitor's
    shop.say(visitor, 'user', 'no'); // written in another tab
    await waitFor(() => expect(shown()).toHaveLength(5));
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(status()).toHaveTextContent('Your message was not sent. Please send it again.');
    expect(field()).toHaveValue('yes');
  });

  describe('and the page is loaded again before its fate is known', () => {
    /** Loads the page again. `meanwhile` is what the shop does in between. */
    async function reload(meanwhile: (shop: FakeShop, visitor: FakeVisitor) => void) {
      const { shop, visitor, requests } = await sayYesAgain((_, visitor) => () => {
        visitor.turn = 'thinking';
        return { status: 504, body: null };
      });
      await waitFor(() => expect(status()).toHaveTextContent('Checking whether'));
      cleanup();
      visitor.turn = 'idle';
      meanwhile(shop, visitor);
      const { user } = renderShop('/');
      await user.click(screen.getByRole('button', { name: 'Chat' }));
      await screen.findByRole('log');
      return { shop, visitor, requests };
    }

    it('finds out that it did not arrive, with the text still there', async () => {
      const { requests } = await reload(() => {});
      await waitFor(() => expect(status()).toHaveTextContent('Your message was not sent.'));
      expect(field()).toHaveValue('yes');
      expect(requests.filter(isPost)).toHaveLength(1);
      expect(window.sessionStorage).toHaveLength(0);
    });

    it('finds out that it arrived, and the field is empty', async () => {
      const { requests } = await reload((shop, visitor) => {
        shop.say(visitor, 'user', 'yes');
        shop.reply(visitor, 'Order placed');
      });
      await waitFor(() => expect(yesses()).toHaveLength(2));
      await waitFor(() => expect(field()).toHaveValue(''));
      await waitFor(() => expect(status()).toBeEmptyDOMElement());
      expect(requests.filter(isPost)).toHaveLength(1);
    });

    it('does not look for it in the conversation after a reset', async () => {
      await reload((shop, visitor) => {
        shop.reset(visitor);
        shop.say(visitor, 'user', 'yes');
      });
      await waitFor(() => expect(status()).toHaveTextContent('because your session was reset'));
      expect(field()).toHaveValue('yes');
    });

    it('does not show it to another visitor', async () => {
      await reload((shop) => {
        const { participantId, token, displayName, language } = shop.join('Eva', 'en');
        saveParticipantSession({ participantId, token, displayName, language });
      });
      expect(field()).toHaveValue('');
      expect(field()).not.toHaveAttribute('readonly');
    });
  });

  it('says when the connection is back, although the shop is still at work', async () => {
    let isOffline = false;
    const { user, visitor } = await openChat({
      intercept: () => () => (isOffline ? lostConnection() : undefined),
    });
    isOffline = true;
    await user.type(field(), 'yes{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('No connection to the shop.'));
    visitor.turn = 'thinking';
    isOffline = false;
    await waitFor(() => expect(status()).toHaveTextContent('Checking whether your message arrived…'));
    expect(status()).not.toHaveTextContent('No connection');
  });

  it('without a connection is said at once, keeps its text, and is cleared up later', async () => {
    let isOffline = false;
    const { user, requests } = await openChat({
      intercept: () => () => (isOffline ? lostConnection() : undefined),
    });
    const turnConnection = (isOn: boolean) => {
      isOffline = !isOn;
      vi.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(isOn);
      window.dispatchEvent(new Event(isOn ? 'online' : 'offline'));
    };
    turnConnection(false);
    await user.type(field(), 'yes{Enter}');
    await waitFor(() => expect(requests.filter(isPost)).toHaveLength(1)); // tried, not kept waiting
    await waitFor(() =>
      expect(status()).toHaveTextContent('No connection to the shop. Your message stays here.'),
    );
    expect(field()).toHaveValue('yes');
    expect(shown()).toEqual([GREETING]);
    turnConnection(true);
    await waitFor(() =>
      expect(status()).toHaveTextContent('Your message was not sent. Please send it again.'),
    );
    expect(field()).toHaveValue('yes');
    await user.click(sendButton());
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
    expect(requests.filter(isPost)).toHaveLength(2);
  });

  it('that met a reset is not sent, and the new conversation is shown', async () => {
    let isReset = false;
    const { user } = await sayYesAgain((shop, visitor) => () => {
      if (isReset) return undefined;
      isReset = true;
      shop.reset(visitor);
      return VISIT_RESET;
    });
    await waitFor(() => expect(status()).toHaveTextContent('because your session was reset'));
    await waitFor(() => expect(shown()).toEqual([GREETING]));
    expect(field()).toHaveValue('yes');
    expect(loadParticipantSession()).not.toBeNull();
    await user.type(field(), '{Enter}');
    await waitFor(() => expect(shown()).toEqual([GREETING, 'You: yes']));
  });

  it('is not looked for in the conversation after a reset', async () => {
    await sayYesAgain((shop, visitor) => () => {
      shop.reset(visitor);
      shop.say(visitor, 'user', 'yes'); // written in another tab
      return { status: 504, body: null };
    });
    await waitFor(() => expect(status()).toHaveTextContent('because your session was reset'));
    expect(field()).toHaveValue('yes');
  });

  it('because the agent is answering in another tab keeps the text', async () => {
    const { visitor } = await sayYesAgain((_, visitor) => (_request, give) => {
      visitor.turn = 'thinking';
      return give();
    });
    await waitFor(() => expect(status()).toHaveTextContent('the salesperson was still answering'));
    expect(field()).toHaveValue('yes');
    visitor.turn = 'idle';
    await waitFor(() => expect(sendButton()).toHaveAttribute('aria-disabled', 'false'));
  });

  it('that the shop does not take says so until the text is changed', async () => {
    const { user } = await sayYesAgain(() => () => ({
      status: 422,
      body: { error: 'validation_failed', field: 'text' },
    }));
    await waitFor(() => expect(status()).toHaveTextContent('Please change it and send it again.'));
    expect(field()).toHaveValue('yes');
    await user.type(field(), '!');
    expect(status()).toBeEmptyDOMElement();
  });

  it('is not sent again after the page was left', async () => {
    const { requests } = await sayYesAgain((_, visitor) => () => {
      visitor.turn = 'thinking';
      return { status: 504, body: null };
    });
    await waitFor(() => expect(status()).toHaveTextContent('Checking whether your message arrived…'));
    cleanup();
    await new Promise((resolve) => setTimeout(resolve, 1_500)); // longer than a first retry waits
    expect(requests.filter(isPost)).toHaveLength(1);
    const count = requests.length;
    await new Promise((resolve) => setTimeout(resolve, 300)); // five polls
    expect(requests).toHaveLength(count); // nor looked for any more
  });

  it('with a 401 ends the session', async () => {
    const { router } = await sayYesAgain(
      () => () => ({ status: 401, body: { error: 'invalid_token' } }),
      { path: '/order' },
    );
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    expect(loadParticipantSession()).toBeNull();
    await waitFor(() => expect(screen.queryByRole('log')).toBeNull());
  });

  it('with a late 401 leaves the session that has begun since', async () => {
    let refuse = () => {};
    const { shop } = await sayYesAgain(
      () => () =>
        new Promise((resolve) => {
          refuse = () => resolve({ status: 401, body: { error: 'invalid_token' } });
        }),
    );
    const { participantId, token, displayName, language } = shop.join('Eva', 'en');
    const next = { participantId, token, displayName, language };
    saveParticipantSession(next);
    act(() => void window.dispatchEvent(new StorageEvent('storage', { key: 'salesperson.participant' })));
    await act(async () => refuse());
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(loadParticipantSession()).toEqual(next);
  });
});

describe('a turn without an answer', () => {
  const NO_ANSWER = 'No answer came to your last message. You can write again.';

  it('says so, and the next message works', async () => {
    const { shop, visitor, user } = await openChat();
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    shop.fail(visitor);
    await waitFor(() => expect(status()).toHaveTextContent(NO_ANSWER));
    await user.type(field(), 'hi again{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    expect(status()).not.toHaveTextContent(NO_ANSWER);
    shop.reply(visitor, 'here I am');
    await screen.findByText('here I am');
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
  });

  it('is said although the visitor wanted to send the next message before', async () => {
    const { shop, visitor, user } = await openChat();
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    await waitFor(() => expect(field()).toHaveValue(''));
    await user.type(field(), 'hi again{Enter}');
    expect(status()).toHaveTextContent('Send it after the answer.');
    shop.fail(visitor);
    await waitFor(() => expect(status()).toHaveTextContent(NO_ANSWER));
    expect(status()).not.toHaveTextContent('Send it after the answer.');
    expect(field()).toHaveValue('hi again');
  });

  it('is not spoken of beside a message that was not sent', async () => {
    let isDown = false;
    const { shop, visitor, user } = await openChat({
      intercept: () => (request) => (isPost(request) && isDown ? lostConnection() : undefined),
    });
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
    shop.fail(visitor);
    await waitFor(() => expect(status()).toHaveTextContent(NO_ANSWER));
    isDown = true;
    await user.type(field(), 'hi again{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('Your message was not sent.'));
    expect(status()).not.toHaveTextContent(NO_ANSWER);
  });

  it('of a shop that is shutting down is said too, with the message in the conversation', async () => {
    const { shop, visitor, user } = await openChat({
      hasAgent: false,
      intercept: () => (request, give) => {
        if (!isPost(request)) return undefined;
        give();
        return { status: 503, body: { error: 'turn_not_scheduled' } };
      },
    });
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent(NO_ANSWER));
    expect(shown()).toEqual([GREETING, 'You: hi']);
    expect(field()).toHaveValue('');
    shop.say(visitor, 'assistant', 'Your cart: …'); // a checkout
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
  });
});

/** What the server posts when its model falls silent after a change, and after an order. */
const FACTS = {
  en: {
    change:
      'Added 1 × Mouse\n\nYour cart:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99',
    order:
      'Order placed:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99\nDelivery address: 12 Elm Street\nThank you for your order! If you need anything else, just write.',
    cart: 'Your cart:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99',
  },
  'pt-BR': {
    change:
      'Adicionado: 1 × Mouse\n\nSeu carrinho:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99',
    order:
      'Pedido feito:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nEndereço de entrega: Rua das Flores, 12\nAgradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.',
    cart: 'Seu carrinho:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99',
  },
  es: {
    change:
      'Agregado: 1 × Mouse\n\nTu carrito:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99',
    order:
      'Pedido realizado:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99\nDirección de entrega: Calle Mayor 12\n¡Gracias por tu pedido! Si necesitas algo más, solo escribe.',
    cart: 'Tu carrito:\n- 1 × Mouse: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99',
  },
};

describe.each([
  {
    language: 'en' as const,
    noAnswer: 'No answer came to your last message. You can write again.',
    cartChange:
      'Your cart was changed, as shown above. The salesperson could not say more. You can write again.',
    order:
      'Your order was placed, as shown above. The salesperson could not say more. You can write again.',
    facts: 'The salesperson could not say more. You can write again.',
  },
  {
    language: 'pt-BR' as const,
    noAnswer: 'A sua última mensagem ficou sem resposta. Você pode escrever de novo.',
    cartChange:
      'O seu carrinho foi alterado, como mostrado acima. O vendedor não conseguiu dizer mais nada. Você pode escrever de novo.',
    order:
      'O seu pedido foi feito, como mostrado acima. O vendedor não conseguiu dizer mais nada. Você pode escrever de novo.',
    facts: 'O vendedor não conseguiu dizer mais nada. Você pode escrever de novo.',
  },
  {
    language: 'es' as const,
    noAnswer: 'Tu último mensaje quedó sin respuesta. Puedes escribir de nuevo.',
    cartChange:
      'Tu carrito se modificó, como se muestra arriba. El vendedor no pudo decir nada más. Puedes escribir de nuevo.',
    order:
      'Tu pedido se realizó, como se muestra arriba. El vendedor no pudo decir nada más. Puedes escribir de nuevo.',
    facts: 'El vendedor no pudo decir nada más. Puedes escribir de nuevo.',
  },
])('a turn whose end fails, in $language', ({ language, noAnswer, cartChange, order, facts }) => {
  it.each([
    ['nothing stands there', [], noAnswer],
    ['an answer stands there', ['Wireless Mouse Pro: $29.99\n\nThe mouse!'], ''],
    ['the agent also spoke about the change', [`${FACTS[language].change}\n\nOK!`], ''],
    ["only the shop's word on a change does", [FACTS[language].change], cartChange],
    ["only the shop's word on an order does", [FACTS[language].order], order],
    ['only the cart does', [FACTS[language].cart], facts],
    ['only a list of products does', ['- Mouse: $29.99\n- Pad: $19.99'], facts],
    ["the shop's word on a change follows an answer", ['Sure.', FACTS[language].change], cartChange],
    ["an answer follows the shop's word on a change", [FACTS[language].change, 'Sure.'], ''],
  ])('says what is true when %s, and takes the next message', async (_, posted, expected) => {
    const { shop, visitor, user, requests } = await openChat({
      language,
      // An older turn, with a change of its own.
      before: (shop, visitor) => {
        shop.say(visitor, 'user', 'one');
        shop.say(visitor, 'assistant', FACTS[language].change);
      },
    });
    const said = new Set<string>();
    const listen = new MutationObserver(() => said.add(status().textContent!));
    listen.observe(status(), { childList: true, subtree: true, characterData: true });
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(visitor.turn).toBe('thinking'));
    await waitFor(() => expect(status()).toHaveTextContent(i18n.t('store.chat.thinking')));
    posted.forEach((text) => shop.say(visitor, 'assistant', text));
    shop.fail(visitor);
    await waitFor(() => expect(status().textContent).toBe(expected));
    await waitFor(() => expect(shown()).toHaveLength(4 + posted.length));
    await new Promise((resolve) => setTimeout(resolve, 200)); // some polls
    expect(status().textContent).toBe(expected);
    listen.disconnect();
    // Nothing else in between either: a screen reader would have read it out.
    const others = [...said].filter((text) => text !== expected && !text.startsWith(i18n.t('store.chat.thinking')));
    expect(others.filter((text) => text !== '' && text !== i18n.t('store.chat.progress.sending'))).toEqual([]);

    await user.type(field(), 'hi again{Enter}');
    await waitFor(() => expect(requests.filter(isPost)).toHaveLength(2));
    await waitFor(() => expect(status().textContent).toBe(i18n.t('store.chat.thinking')));
  });
});

it('says nothing about the end of a turn before its last messages are read', async () => {
  let isHeld = false;
  let release: () => void = () => {};
  const { shop, visitor, user } = await openChat({
    intercept: () => async (request) => {
      if (isHeld && isRead(request)) await new Promise<void>((resolve) => (release = resolve));
      return undefined;
    },
  });
  await user.type(field(), 'add a mouse{Enter}');
  await waitFor(() => expect(status()).toHaveTextContent('is answering'));
  isHeld = true;
  shop.say(visitor, 'assistant', FACTS.en.change);
  shop.fail(visitor);
  await waitFor(() => expect(status()).toBeEmptyDOMElement());
  await new Promise((resolve) => setTimeout(resolve, 200));
  expect(status()).toBeEmptyDOMElement();
  isHeld = false;
  await act(async () => release());
  await waitFor(() => expect(status()).toHaveTextContent('Your cart was changed, as shown above.'));
});

it('goes on asking `/state` in its rhythm when a reading outside of it fails', async () => {
  let isDown = false;
  const { visitor, requests, queryClient } = await openChat({
    intercept: () => (request) => (isDown && isState(request) ? lostConnection() : undefined),
  });
  isDown = true;
  const before = requests.filter(isState).length;
  // The chat is drawn last, so this reading has the settings of `useShownState`.
  fireEvent.change(field(), { target: { value: 'h' } });
  void queryClient.invalidateQueries({ queryKey: queryKeys.state(visitor.participantId) });
  // Well before the second that TanStack Query would wait.
  await waitFor(() => expect(requests.filter(isState).length).toBeGreaterThan(before + 3), {
    timeout: 800,
  });
});

describe('what is said of the end of a turn is about that turn', () => {
  /** Every text of the status, in the order in which they appear. */
  function record() {
    const texts = [status().textContent!];
    const listen = new MutationObserver(() => {
      const text = status().textContent!;
      if (text !== texts.at(-1)) texts.push(text);
    });
    listen.observe(status(), { childList: true, subtree: true, characterData: true });
    return texts;
  }
  const THINKING = 'The salesperson is answering';
  const NO_ANSWER = 'No answer came to your last message. You can write again.';
  const CHANGED =
    'Your cart was changed, as shown above. The salesperson could not say more. You can write again.';
  const pause = (ms: number) => act(() => new Promise<void>((resolve) => setTimeout(resolve, ms)));

  /** An open chat whose last turn failed after a change. While `isHeld`, the poll of
   * `/state` waits: the page has the old one. */
  async function afterFailure(isPostLost = false) {
    const poll = { isHeld: false, release: [] as Array<() => void> };
    let isCheck = false;
    const chat = await openChat({
      before: (shop, visitor) => {
        shop.say(visitor, 'user', 'add a mouse');
        shop.say(visitor, 'assistant', FACTS.en.change);
        shop.fail(visitor);
      },
      intercept: () => async (request, answer) => {
        if (isPost(request) && isPostLost) {
          answer();
          poll.isHeld = true;
          isCheck = true;
          return lostConnection();
        }
        // The first one after a lost post asks whether it arrived.
        if (isState(request) && poll.isHeld && !isCheck) {
          await new Promise<void>((resolve) => poll.release.push(resolve));
        }
        if (isState(request)) isCheck = false;
        return undefined;
      },
    });
    await waitFor(() => expect(status()).toHaveTextContent(CHANGED));
    return { ...chat, poll };
  }

  it('when the answer to a post is lost, and the message has arrived', async () => {
    const { shop, visitor, user, poll } = await afterFailure(true);
    await user.type(field(), 'and a pad');
    const texts = record();
    await user.keyboard('{Enter}');
    await screen.findByText('and a pad', { selector: '.msg__text' });
    await pause(200);
    poll.isHeld = false;
    poll.release.forEach((release) => release());
    await waitFor(() => expect(status().textContent).toBe(THINKING));
    shop.fail(visitor);
    await waitFor(() => expect(status().textContent).toBe(NO_ANSWER));
    expect(texts.filter((text) => text === NO_ANSWER)).toHaveLength(1);
    expect(texts.indexOf(NO_ANSWER)).toBeGreaterThan(texts.indexOf(THINKING));
  });

  it.each([
    ['at once', 'thinking' as const, THINKING],
    ['after a place in the queue', 'queued' as const, 'You are next in line.'],
  ])('when another tab writes, `/state` is slower than the messages, and its turn begins %s', async (_, turn, busy) => {
    const { shop, visitor, poll } = await afterFailure();
    const texts = record();
    poll.isHeld = true;
    shop.say(visitor, 'user', 'and a pad');
    visitor.hasFailed = false;
    visitor.turn = turn;
    await screen.findByText('and a pad');
    await pause(200);
    poll.isHeld = false;
    poll.release.forEach((release) => release());
    await waitFor(() => expect(status().textContent).toBe(busy));
    shop.fail(visitor);
    await waitFor(() => expect(status().textContent).toBe(NO_ANSWER));
    expect(texts.filter((text) => text === NO_ANSWER)).toHaveLength(1);
    expect(texts.indexOf(NO_ANSWER)).toBeGreaterThan(texts.indexOf(busy));
  });

  it("when another tab's checkout puts the shop's cart below it", async () => {
    const { shop, visitor, poll } = await afterFailure();
    const texts = record();
    poll.isHeld = true;
    shop.say(visitor, 'assistant', `${FACTS.en.cart}\n\nShall I place this order?`);
    visitor.hasFailed = false;
    await screen.findByText(/Shall I place this order/);
    await pause(200);
    poll.isHeld = false;
    poll.release.forEach((release) => release());
    await pause(300);
    expect(texts).toEqual([CHANGED, '']);
  });

  it('when a checkout waits for the turn and then starts by itself', async () => {
    const { shop, visitor, user, router } = await openChat({
      before: (_, visitor) => visitor.cart.set('mouse', 1),
    });
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent(THINKING));
    await act(() => router.navigate('/cart'));
    await user.click(await screen.findByRole('button', { name: 'Checkout' }));
    await waitFor(() => expect(status()).toHaveTextContent('Your checkout comes right after this answer.'));
    const texts = record();
    shop.fail(visitor);
    await screen.findByText(/What is your delivery address/);
    await pause(300);
    expect(status()).toBeEmptyDOMElement();
    expect(texts.filter((text) => text.includes('could not say more'))).toEqual([]);
  });

  it('when a visitor whose message found no turn goes on in another tab', async () => {
    let isClosing = true;
    const { shop, visitor, user, poll } = await (async () => {
      const poll = { isHeld: false, release: [] as Array<() => void> };
      const chat = await openChat({
        hasAgent: false,
        intercept: () => async (request, give) => {
          if (isState(request) && poll.isHeld) {
            await new Promise<void>((resolve) => poll.release.push(resolve));
          }
          if (!isPost(request) || !isClosing) return undefined;
          give();
          return { status: 503, body: { error: 'turn_not_scheduled' } };
        },
      });
      return { ...chat, poll };
    })();
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status().textContent).toBe(NO_ANSWER));
    isClosing = false;
    poll.isHeld = true;
    shop.say(visitor, 'user', 'and now?');
    visitor.turn = 'thinking';
    await screen.findByText('and now?');
    await waitFor(() => expect(status()).toBeEmptyDOMElement());
    await pause(200);
    expect(status()).toBeEmptyDOMElement();
  });

  it('and nothing is said when the turn went well, also with the facts alone', async () => {
    const { shop, visitor, user } = await openChat();
    await user.type(field(), 'add a mouse{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent(THINKING));
    const texts = record();
    shop.reply(visitor, FACTS.en.change);
    await screen.findByText(/^Added 1/);
    await pause(300);
    expect(texts).toEqual([THINKING, '']);
  });

  it('and says it after the first reading that the message has met', async () => {
    let isHeld = false;
    const waiting: Array<() => void> = [];
    const { shop, visitor, user } = await openChat({
      intercept: () => async (request, answer) => {
        if (!isRead(request) || !isHeld) return undefined;
        const early = answer(); // as the shop was when it was asked
        await new Promise<void>((resolve) => waiting.push(resolve));
        return early;
      },
    });
    await user.type(field(), 'add a mouse');
    const texts = record();
    isHeld = true;
    await user.keyboard('{Enter}');
    await waitFor(() => expect(waiting.length).toBeGreaterThan(0));
    shop.say(visitor, 'assistant', FACTS.en.change);
    shop.fail(visitor);
    isHeld = false;
    waiting.forEach((release) => release());
    await waitFor(() => expect(status().textContent).toBe(CHANGED));
    expect(texts).not.toContain(NO_ANSWER);
  });

  it('is said at once, not at the next poll, and after a reload too', async () => {
    const { shop, visitor, user, queryClient } = await openChat();
    await user.type(field(), 'show me the cart{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent(THINKING));
    await waitFor(() => expect(field()).toHaveValue(''));
    TIMES.poll = 600_000;
    await pause(100);
    shop.say(visitor, 'assistant', FACTS.en.cart);
    shop.fail(visitor);
    void queryClient.invalidateQueries({ queryKey: queryKeys.state(visitor.participantId) });
    const SHORT = 'The salesperson could not say more. You can write again.';
    await waitFor(() => expect(status().textContent).toBe(SHORT), { timeout: 1000 });
    cleanup();
    const again = renderShop('/');
    await again.user.click(screen.getByRole('button', { name: 'Chat' }));
    await waitFor(() => expect(status().textContent).toBe(SHORT), { timeout: 1000 });
  });
});

describe('a turn that takes long', () => {
  const SLOW = 'This is taking longer than usual.';

  beforeEach(() => {
    TIMES.poll = 2000;
    vi.useFakeTimers({ shouldAdvanceTime: true });
  });
  afterEach(() => vi.useRealTimers());

  const pass = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms));
  /** Until `ms` after `start`. A test's own steps take a little time as well. */
  const passUntil = (start: number, ms: number) => pass(start + ms - Date.now());
  /** Sends `text`; the time at which the agent was seen at work on it. */
  async function ask(user: Awaited<ReturnType<typeof openChat>>['user'], text = 'hi') {
    await user.type(field(), `${text}{Enter}`);
    await waitFor(() => expect(status()).toHaveTextContent(i18n.t('store.chat.thinking')));
    return Date.now();
  }
  /** As a reload does: the page is gone, what the browser keeps is not. */
  async function reload() {
    cleanup();
    const { user } = renderShop('/');
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    await waitFor(() => expect(status()).toHaveTextContent('is answering'));
  }

  it.each([
    ['en', SLOW],
    ['pt-BR', 'Está demorando mais do que o normal.'],
    ['es', 'Está tardando más de lo habitual.'],
  ])('says so after 15 seconds until the answer is there, in %s', async (language, note) => {
    const { shop, visitor, user } = await openChat({ language });
    const start = await ask(user);
    await passUntil(start, 14_000);
    expect(status().textContent).toBe(i18n.t('store.chat.thinking'));
    await passUntil(start, 15_500);
    expect(status().textContent).toBe(`${i18n.t('store.chat.thinking')}${note}`);
    shop.reply(visitor, 'here I am');
    await pass(2500);
    expect(status()).toBeEmptyDOMElement();
  });

  it('goes over to the note of a turn that failed', async () => {
    const { shop, visitor, user } = await openChat();
    const start = await ask(user);
    await passUntil(start, 44_000);
    expect(status()).toHaveTextContent(SLOW);
    shop.fail(visitor);
    await pass(2500);
    expect(status().textContent).toBe('No answer came to your last message. You can write again.');
  });

  it('is announced once, however often the shop is read again', async () => {
    const { user } = await openChat();
    const start = await ask(user);
    const added: string[] = [];
    const listen = new MutationObserver((changes) =>
      changes.forEach(({ addedNodes, type }) =>
        added.push(...(type === 'childList' ? [...addedNodes].map((node) => node.textContent!) : [type])),
      ),
    );
    listen.observe(status(), { childList: true, subtree: true, characterData: true, attributes: true });
    await passUntil(start, 45_000);
    listen.disconnect();
    expect(added).toEqual([SLOW]);
  });

  it('is not said in the queue, and counts from its end', async () => {
    const { visitor, user } = await openChat({
      intercept: (_, visitor) => (request, answer) => {
        if (!isPost(request)) return undefined;
        const given = answer();
        Object.assign(visitor, { turn: 'queued', queuePosition: 1 });
        return given;
      },
    });
    await user.type(field(), 'hi{Enter}');
    await waitFor(() => expect(status()).toHaveTextContent('1 person is ahead of you.'));
    await pass(60_000);
    expect(status().textContent).toBe('1 person is ahead of you.');
    visitor.queuePosition = 0;
    await pass(20_000);
    expect(status().textContent).toBe('You are next in line.');
    visitor.turn = 'thinking';
    await pass(2000);
    expect(status().textContent).toBe('The salesperson is answering');
    await pass(12_500);
    expect(status().textContent).toBe('The salesperson is answering');
    await pass(3000);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('counts on over a reload', async () => {
    const { user } = await openChat();
    const start = await ask(user);
    await passUntil(start, 10_000);
    await reload();
    await passUntil(start, 14_000);
    expect(status()).not.toHaveTextContent(SLOW);
    await passUntil(start, 15_500);
    expect(status()).toHaveTextContent(SLOW);
    await reload();
    await pass(100);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('comes also when the browser keeps nothing', async () => {
    const { user } = await openChat();
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    const start = await ask(user);
    await passUntil(start, 15_500);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('counts from the loading of the page when it cannot know more', async () => {
    await openChat({
      before: (shop, visitor) => {
        shop.say(visitor, 'user', 'hi');
        visitor.turn = 'thinking';
        // What another conversation has left in this tab.
        window.sessionStorage.setItem('salesperson.turnStart', '{"at":0,"messageId":"m-other"}');
      },
    });
    const start = Date.now();
    await passUntil(start, 14_000);
    expect(status().textContent).toBe('The salesperson is answering');
    await passUntil(start, 15_500);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('counts on while the visitor is on another page and has closed the chat', async () => {
    const { user, router } = await openChat();
    const start = await ask(user);
    await act(() => router.navigate('/cart'));
    await user.click(screen.getByRole('button', { name: 'Close chat' }));
    await passUntil(start, 13_000);
    await user.click(screen.getByRole('button', { name: 'Chat' }));
    expect(status()).not.toHaveTextContent(SLOW);
    await passUntil(start, 15_500);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('counts each message by itself, also one that another tab sent between two readings', async () => {
    const { shop, visitor, user } = await openChat();
    const first = await ask(user);
    await passUntil(first, 10_000);
    shop.reply(visitor, 'yes?');
    await pass(2500);
    const second = await ask(user, 'two');
    await passUntil(second, 10_000);
    expect(status()).not.toHaveTextContent(SLOW);
    shop.reply(visitor, 'yes?');
    shop.say(visitor, 'user', 'three');
    visitor.turn = 'thinking';
    await pass(14_000);
    expect(status()).toHaveTextContent('is answering');
    expect(status()).not.toHaveTextContent(SLOW);
    await pass(3500);
    expect(status()).toHaveTextContent(SLOW);
  });

  it('is not said while the shop cannot be reached', async () => {
    let isDown = false;
    const { user } = await openChat({
      intercept: () => () => (isDown ? lostConnection() : undefined),
    });
    const start = await ask(user);
    isDown = true;
    await passUntil(start, 20_000);
    expect(status()).toHaveTextContent('No connection to the shop.');
    expect(status()).not.toHaveTextContent(SLOW);
    isDown = false;
    await pass(3000);
    expect(status().textContent).toBe(`The salesperson is answering${SLOW}`);
  });
});

it.each([
  ['pt-BR', 'Vendedor: Boas-vindas à Synthwire, Ada. Pergunte sobre qualquer produto.', 'Sua mensagem', 'Enviar'],
  ['es', 'Vendedor: Te damos la bienvenida a Synthwire, Ada. Pregúntame por cualquier producto.', 'Tu mensaje', 'Enviar'],
])('speaks %s', async (language, greeting, label, send) => {
  await openChat({ language });
  expect(shown()).toEqual([greeting]);
  expect(screen.getByRole('textbox', { name: label })).toBeVisible();
  expect(screen.getByRole('button', { name: send })).toBeVisible();
});
