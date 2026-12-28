import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { loadParticipantSession } from '../session/storage';
import { FakeShop, type FakeVisitor, type ShopAnswer, type ShopRequest, VISIT_RESET } from '../testing/fakeShop';
import { type Intercept, catalogueIn, openAsVisitor, renderShop, serveShop } from '../testing/shop';

vi.mock('../api/polling', () => ({ POLL_INTERVAL_MS: 60 }));
/** How long a question takes no answer here. */
const opening = vi.hoisted(() => ({ moment: 60 }));
vi.mock('../layout/answersAfter', () => ({
  get ANSWERS_AFTER_MS() {
    return opening.moment;
  },
}));

beforeEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
});
afterEach(async () => {
  opening.moment = 60;
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

const isReset = ({ path }: ShopRequest) => path === '/shop/api/reset';
const button = (name: string) => screen.getByRole('button', { name });
const details = () =>
  within(screen.getByRole('region', { name: 'Your details' }))
    .getAllByRole('definition')
    .map((detail) => detail.textContent);
const resetPart = () => screen.getByRole('region', { name: 'Start over' });

/** Somebody who has done everything there is to do. */
function busyVisitor(shop: FakeShop, visitor: FakeVisitor) {
  visitor.address = '12 Elm Street';
  visitor.cart.set('speaker', 1);
  shop.placeOrder(visitor);
  visitor.cart.set('mouse', 2);
  shop.say(visitor, 'user', 'hello');
  shop.say(visitor, 'assistant', 'good day');
}

it('shows name, language and address', async () => {
  await openAsVisitor('/profile', { language: 'pt-BR', before: busyVisitor });
  await screen.findByText('12 Elm Street');
  const [name, language, address] = within(screen.getByRole('region', { name: 'Seus dados' }))
    .getAllByRole('definition')
    .map((detail) => detail.textContent);
  expect([name, address]).toEqual(['Ada', '12 Elm Street']);
  expect(language).toBe(
    'Português (Brasil)Fixo desde a sua primeira mensagem no chat, até você redefinir a sua sessão.',
  );
});

it('says that there is no address yet, and nothing of a fixed language', async () => {
  await openAsVisitor('/profile');
  await screen.findByText('Ada');
  expect(details()).toEqual(['Ada', 'English', 'None yet. The salesperson asks for it when you order.']);
});

it('without a name there is nothing to show or to reset', async () => {
  serveShop(new FakeShop(catalogueIn));
  renderShop('/profile');
  expect(screen.getByText('You have not given a name yet.')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Reset my session' })).not.toBeInTheDocument();
});

describe('the reset', () => {
  const canAnswer = (yes: string) =>
    waitFor(() => expect(button(yes)).toHaveAttribute('aria-disabled', 'false'));
  async function open(intercept?: (shop: FakeShop, visitor: FakeVisitor) => Intercept, language = 'en') {
    const given = await openAsVisitor('/profile', { before: busyVisitor, intercept, language });
    await screen.findByText('12 Elm Street');
    return {
      ...given,
      resets: () => given.requests.filter(isReset).length,
      ask: async () => {
        await given.user.click(button('Reset my session'));
        await canAnswer('Yes, reset');
      },
      confirm: () => given.user.click(button('Yes, reset')),
    };
  }
  const always = (answer: ShopAnswer) => () => (request: ShopRequest) =>
    isReset(request) ? answer : undefined;

  it('asks first, and "Cancel" sends nothing', async () => {
    const { user, ask, resets, visitor } = await open();
    await ask();
    const question = screen.getByText('Reset now? This cannot be undone.');
    expect(question).toHaveFocus();
    await user.click(button('Cancel'));
    expect(question).not.toBeInTheDocument();
    expect(button('Reset my session')).toHaveFocus();
    expect(resets()).toBe(0);
    expect(visitor.cart.size).toBe(1);
  });

  it('takes no answer in the first moment, from a second press for example', async () => {
    opening.moment = 500;
    const { user, resets } = await open();
    await user.dblClick(button('Reset my session'));
    for (const name of ['Yes, reset', 'Cancel']) {
      expect(button(name)).toHaveAttribute('aria-disabled', 'true');
      act(() => button(name).click());
      expect(screen.getByText('Reset now? This cannot be undone.')).toBeInTheDocument();
    }
    await act(() => new Promise((resolve) => setTimeout(resolve, 100))); // a request leaves a little later
    expect(resets()).toBe(0);
  });

  it('starts over on the same page, with the same name and session, and the language free again', async () => {
    const { ask, confirm, router, visitor, user } = await open();
    const before = loadParticipantSession();
    await user.click(button('Chat'));
    await waitFor(() => expect(screen.getByRole('log')).toHaveTextContent('good day'));
    await ask();
    await confirm();
    expect(await screen.findByText(/Your session was reset/)).toBeInTheDocument();
    expect(button('Reset my session')).toHaveFocus();
    // All of it at the moment it says so.
    expect(details()).toEqual(['Ada', 'English', 'None yet. The salesperson asks for it when you order.']);
    expect(screen.getByRole('link', { name: 'Cart, empty' })).toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole('log')).not.toHaveTextContent('good day'));
    expect(screen.getByRole('log')).toHaveTextContent('Welcome to Synthwire, Ada');
    expect(router.state.location.pathname).toBe('/profile');
    expect(loadParticipantSession()).toEqual(before);
    expect(visitor.order).toBeNull();
    expect(screen.getByRole('option', { name: 'Español' })).toBeEnabled();
  });

  it.each<[string, ShopAnswer | undefined]>([
    ['done', undefined],
    ['unconfirmed', { status: 504, body: { error: 'reset_state_unknown' } }],
  ])('is not called %s before the new state is here', async (_, instead) => {
    let release: (() => void) | undefined;
    let isOver = false;
    const { ask, confirm } = await open(() => async (request, answer) => {
      if (isReset(request)) {
        isOver = true;
        answer();
        return instead;
      }
      if (isOver && request.path === '/shop/api/state') {
        await new Promise<void>((resolve) => (release = resolve));
      }
      return undefined;
    });
    await ask();
    await confirm();
    await waitFor(() => expect(release).toBeDefined());
    await act(() => new Promise((resolve) => setTimeout(resolve, 200)));
    expect(button('Resetting…')).toBeInTheDocument();
    expect(within(resetPart()).getByRole('status')).toBeEmptyDOMElement();
    isOver = false;
    release!();
    expect(await screen.findByText(/Your session was reset/)).toBeInTheDocument();
  });

  it('is sent once by a double click, and cannot be cancelled on its way', async () => {
    let answerIt = () => {};
    const { ask, user, resets } = await open(() => (request, answer) =>
      isReset(request) ? new Promise((resolve) => (answerIt = () => resolve(answer()))) : undefined,
    );
    await ask();
    await user.dblClick(button('Yes, reset'));
    expect(button('Resetting…')).toHaveAttribute('aria-disabled', 'true');
    await user.click(button('Cancel'));
    expect(button('Resetting…')).toBeInTheDocument();
    answerIt();
    await screen.findByText(/Your session was reset/);
    expect(resets()).toBe(1);
  });

  it.each<[string, ShopAnswer, string]>([
    ['503', { status: 503, body: { error: 'quiesce_timeout' } }, 'Something went wrong and nothing was reset.'],
    ['504', { status: 504, body: { error: 'reset_state_unknown' } }, 'We could not confirm whether that worked.'],
    ['409', { status: 409, body: { error: 'unscoped_participant' } }, 'Your session no longer belongs to this shop.'],
    ['500', { status: 500, body: null }, 'The shop answered with an error (500).'],
  ])('%s: says what it means, and asks again', async (status, answer, text) => {
    const { ask, confirm } = await open(always(answer));
    await ask();
    await confirm();
    expect(await screen.findByText(text, { exact: false })).toBeInTheDocument();
    if (status === '409') expect(resetPart()).not.toHaveTextContent(/try again/i);
    expect(resetPart()).not.toHaveTextContent('was reset. You can go on');
    expect(button('Yes, reset')).toBeInTheDocument();
  });

  it('says that it cannot tell when the connection was lost, and nothing was reset', async () => {
    const { ask, confirm } = await open(() => (request) =>
      isReset(request) ? Promise.reject(new TypeError('Failed to fetch')) : undefined,
    );
    await ask();
    await confirm();
    expect(await screen.findByText(/could not confirm whether that worked/)).toBeInTheDocument();
  });

  it.each(['504', 'a lost connection'])('%s: is done all the same when the conversation is a new one', async (how) => {
    const { ask, confirm } = await open(() => (request, answer) => {
      if (!isReset(request)) return undefined;
      answer();
      return how === '504'
        ? { status: 504, body: { error: 'reset_state_unknown' } }
        : Promise.reject(new TypeError('Failed to fetch'));
    });
    await ask();
    await confirm();
    expect(await screen.findByText(/Your session was reset/)).toBeInTheDocument();
    expect(screen.queryByText(/could not confirm/)).not.toBeInTheDocument();
  });

  it.each([500, 503])('is done, not failed, when the conversation is a new one, also after a %i', async (code) => {
    const { ask, confirm } = await open(() => (request, answer) => {
      if (!isReset(request)) return undefined;
      answer();
      return { status: code, body: { error: 'graph_unavailable' } };
    });
    await ask();
    await confirm();
    expect(await screen.findByText(/Your session was reset/)).toBeInTheDocument();
    expect(resetPart()).not.toHaveTextContent(/nothing was reset|with an error/);
    expect(button('Reset my session')).toBeInTheDocument();
  });

  it('can be done a second time', async () => {
    const { ask, confirm, resets, visitor } = await open();
    await ask();
    await confirm();
    await screen.findByText(/Your session was reset/);
    visitor.cart.set('mouse', 4);
    await ask();
    expect(screen.getByText('Reset now? This cannot be undone.')).toHaveFocus();
    expect(resetPart()).not.toHaveTextContent('Your session was reset');
    await confirm();
    await screen.findByText(/Your session was reset/);
    expect(resets()).toBe(2);
    expect(visitor.cart.size).toBe(0);
  });

  it('leaves the focus with a visitor who has gone on to the chat', async () => {
    let answerIt = () => {};
    const { ask, confirm, user } = await open(() => (request, answer) =>
      isReset(request) ? new Promise((resolve) => (answerIt = () => resolve(answer()))) : undefined,
    );
    await user.click(button('Chat'));
    const field = await screen.findByRole('textbox');
    await ask();
    await confirm();
    await user.click(field);
    answerIt();
    await screen.findByText(/Your session was reset/);
    expect(field).toHaveFocus();
  });

  describe('and what is in the text field of the chat', () => {
    const isPost = ({ method, path }: ShopRequest) => method === 'POST' && path === '/shop/api/messages';
    const field = () => screen.getByRole('textbox');
    const chatStatus = () =>
      within(screen.getByRole('complementary', { name: 'Chat with the salesperson' })).getByRole('status');
    async function write(text: string, intercept?: (shop: FakeShop, visitor: FakeVisitor) => Intercept) {
      const given = await open(intercept);
      await given.user.click(button('Chat'));
      await waitFor(() => expect(screen.getByRole('log')).toHaveTextContent('good day'));
      await given.user.type(field(), text);
      return given;
    }

    it('goes with the chat, and so does the note that it was not sent', async () => {
      const { ask, confirm } = await write('my secret{Enter}', always422());
      await waitFor(() => expect(chatStatus()).toHaveTextContent('Please change it and send it again.'));
      await ask();
      await confirm();
      await screen.findByText(/Your session was reset/);
      await waitFor(() => expect(field()).toHaveValue(''));
      expect(chatStatus()).toBeEmptyDOMElement();
    });

    it('goes also when the reset is only known by the new conversation', async () => {
      const { ask, confirm } = await write('half a', () => (request, answer) => {
        if (!isReset(request)) return undefined;
        answer();
        return { status: 504, body: { error: 'reset_state_unknown' } };
      });
      await ask();
      await confirm();
      await screen.findByText(/Your session was reset/);
      await waitFor(() => expect(field()).toHaveValue(''));
    });

    it('stays when nothing was reset', async () => {
      const { ask, confirm } = await write('half a', always({ status: 503, body: { error: 'quiesce_timeout' } }));
      await ask();
      await confirm();
      await screen.findByText(/nothing was reset/);
      expect(field()).toHaveValue('half a');
    });

    it('stays when the reset was made in another tab', async () => {
      const { shop, visitor } = await write('half a');
      shop.reset(visitor);
      await waitFor(() => expect(details()[2]).toMatch(/^None yet/));
      await waitFor(() => expect(screen.getByRole('log')).toHaveTextContent('Welcome to Synthwire'));
      expect(field()).toHaveValue('half a');
    });

    it('stays when another tab resets the conversation after this one did', async () => {
      const { ask, confirm, shop, visitor, user } = await write('half a');
      await ask();
      await confirm();
      await waitFor(() => expect(field()).toHaveValue(''));
      await user.type(field(), 'half b');
      visitor.address = '9 Oak Avenue';
      await screen.findByText('9 Oak Avenue');
      shop.reset(visitor);
      await waitFor(() => expect(details()[2]).toMatch(/^None yet/));
      expect(field()).toHaveValue('half b');
    });

    it('goes with the note that an earlier reset had stopped it', async () => {
      const { ask, confirm } = await write('hello?{Enter}', (shop, visitor) => (request) => {
        if (!isPost(request)) return undefined;
        shop.reset(visitor); // in another tab
        return VISIT_RESET;
      });
      await waitFor(() => expect(chatStatus()).toHaveTextContent('because your session was reset'));
      await ask();
      await confirm();
      await waitFor(() => expect(field()).toHaveValue(''));
      expect(chatStatus()).toBeEmptyDOMElement();
    });

    it('stays while the message is on its way, and is said not to be sent', async () => {
      let lose = () => {};
      const { ask, confirm } = await write('hello?{Enter}', () => (request) =>
        isPost(request)
          ? new Promise((resolve) => (lose = () => resolve({ status: 504, body: null })))
          : undefined,
      );
      await ask();
      await confirm();
      await screen.findByText(/Your session was reset/);
      lose();
      await waitFor(() => expect(chatStatus()).toHaveTextContent('because your session was reset'));
      expect(field()).toHaveValue('hello?');
    });

    function always422() {
      return () => (request: ShopRequest) =>
        isPost(request) ? { status: 422, body: { error: 'validation_failed', field: 'text' } } : undefined;
    }
  });

  it('takes the old failure away while it is tried again', async () => {
    let isFirst = true;
    const { ask, confirm } = await open(() => (request) => {
      if (!isReset(request)) return undefined;
      if (!isFirst) return new Promise(() => {});
      isFirst = false;
      return { status: 503, body: { error: 'quiesce_timeout' } };
    });
    await ask();
    await confirm();
    await screen.findByText(/nothing was reset/);
    await confirm();
    expect(screen.queryByText(/nothing was reset/)).not.toBeInTheDocument();
  });

  it('401: the session has ended, and the shop starts anew', async () => {
    const { ask, confirm, router } = await open(always({ status: 401, body: { error: 'invalid_token' } }));
    await ask();
    await confirm();
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    expect(loadParticipantSession()).toBeNull();
  });

  it.each([
    ['pt-BR', 'Redefinir minha sessão', 'Sim, redefinir', 'não foi possível|nada foi redefinido'],
    ['es', 'Restablecer mi sesión', 'Sí, restablecer', 'no se restableció nada'],
  ])('is in the visitor\'s language (%s)', async (language, start, yes, text) => {
    const { user } = await open(always({ status: 503, body: { error: 'quiesce_timeout' } }), language);
    await user.click(button(start));
    await canAnswer(yes);
    await user.click(button(yes));
    expect(await screen.findByText(new RegExp(text))).toBeInTheDocument();
  });

  it('ends a checkout that was still waiting', async () => {
    const { ask, confirm, router, user, shop, visitor, requests } = await open();
    await router.navigate('/cart');
    visitor.turn = 'thinking';
    await user.click(await screen.findByRole('button', { name: 'Checkout' }));
    await screen.findByText(/comes right after this answer/);
    await router.navigate('/profile');
    await screen.findByText('12 Elm Street');
    await ask();
    await confirm();
    await screen.findByText(/Your session was reset/);
    expect(screen.queryByText(/comes right after this answer/)).not.toBeInTheDocument();
    visitor.cart.set('mouse', 1);
    await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
    expect(requests.filter(({ path }) => path === '/shop/api/checkout')).toHaveLength(1);
    expect(visitor.messages).toEqual([]);
    expect(shop.unexpected).toEqual([]);
  });
});
