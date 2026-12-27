import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { loadParticipantSession } from '../session/storage';
import { FakeShop, type FakeVisitor, type ShopAnswer, type ShopRequest } from '../testing/fakeShop';
import { type Intercept, catalogueIn, openAsVisitor, renderShop, serveShop } from '../testing/shop';

vi.mock('../api/polling', () => ({ POLL_INTERVAL_MS: 60 }));

beforeEach(() => window.localStorage.clear());
afterEach(async () => {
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
  async function open(intercept?: (shop: FakeShop, visitor: FakeVisitor) => Intercept, language = 'en') {
    const given = await openAsVisitor('/profile', { before: busyVisitor, intercept, language });
    await screen.findByText('12 Elm Street');
    return {
      ...given,
      resets: () => given.requests.filter(isReset).length,
      ask: () => given.user.click(button('Reset my session')),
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
