// The storefront's shell around a page: header, cart count, chat dock, focus.
import { act, cleanup, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { loadParticipantSession, saveParticipantSession } from '../session/storage';
import { FakeShop } from '../testing/fakeShop';
import { catalogueIn, renderShop, serveShop, startShopServer } from '../testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

/** The visitor `startShopServer` knows, who is not asked for a name any more. */
const giveName = () =>
  saveParticipantSession({
    participantId: 'p-1',
    token: 'tok-1',
    displayName: 'Ada',
    language: 'en',
  });

const nav = () => within(screen.getByRole('navigation', { name: 'Main' }));
const linkNames = () => nav().getAllByRole('link').map((link) => link.textContent);
const chatButton = () => screen.getByRole('button', { name: 'Chat' });
const dock = () => screen.queryByRole('complementary', { name: 'Chat with the salesperson' });

describe('the menu', () => {
  it('lists the categories with two or more products, largest first, and follows the language', async () => {
    startShopServer();
    renderShop('/');
    await nav().findByRole('link', { name: 'Audio' });
    expect(linkNames()).toEqual(['All gear', 'Peripherals', 'Audio']);

    await act(() => i18n.changeLanguage('pt-BR'));
    const translated = within(await screen.findByRole('navigation', { name: 'Principal' }));
    expect(await translated.findByRole('link', { name: 'Áudio' })).toHaveAttribute(
      'href',
      '/products?cat=Audio',
    );
  });

  it('marks the page the visitor is on', async () => {
    startShopServer();
    const { user } = renderShop('/products?cat=Audio');
    const audio = await nav().findByRole('link', { name: 'Audio' });
    expect(audio).toHaveAttribute('aria-current', 'page');
    expect(nav().getByRole('link', { name: 'All gear' })).not.toHaveAttribute('aria-current');

    await user.click(nav().getByRole('link', { name: 'All gear' }));
    expect(nav().getByRole('link', { name: 'All gear' })).toHaveAttribute('aria-current', 'page');
    expect(audio).not.toHaveAttribute('aria-current');

    await user.click(screen.getByRole('link', { name: 'Order' }));
    expect(screen.getByRole('link', { name: 'Order' })).toHaveAttribute('aria-current', 'page');
    expect(nav().getByRole('link', { name: 'All gear' })).not.toHaveAttribute('aria-current');
  });

  it('on a phone holds order and profile too, closes on Escape and after a choice', async () => {
    startShopServer();
    const { user, router } = renderShop('/', { phone: true });
    await nav().findByRole('link', { name: 'Audio' });
    expect(linkNames()).toEqual(['All gear', 'Peripherals', 'Audio', 'Order', 'Profile']);

    const button = screen.getByRole('button', { name: 'Menu' });
    expect(button).toHaveAttribute('aria-expanded', 'false');
    await user.click(button);
    expect(button).toHaveAttribute('aria-expanded', 'true');
    await user.tab();
    expect(nav().getByRole('link', { name: 'All gear' })).toHaveFocus();
    await user.keyboard('{Escape}');
    expect(button).toHaveAttribute('aria-expanded', 'false');
    expect(button).toHaveFocus();

    await user.click(button);
    await user.click(nav().getByRole('link', { name: 'Profile' }));
    expect(router.state.location.pathname).toBe('/profile');
    expect(button).toHaveAttribute('aria-expanded', 'false');
  });
});

describe('the phone menu', () => {
  it.each([
    ['Profile', '/profile'],
    ['Audio', '/products'], // the same page, with a filter
  ])('stays closed when the visitor chooses "%s" and goes back', async (name, path) => {
    startShopServer();
    const { user, router } = renderShop('/products', { phone: true });
    const button = screen.getByRole('button', { name: 'Menu' });
    await user.click(button);
    await user.click(await nav().findByRole('link', { name }));
    expect(router.state.location.pathname).toBe(path);
    await act(() => router.navigate(-1));
    expect(router.state.location).toMatchObject({ pathname: '/products', search: '' });
    expect(button).toHaveAttribute('aria-expanded', 'false');
  });

  it('gives the focus back to its button when the choice keeps the visitor on the page', async () => {
    startShopServer();
    const { user, router } = renderShop('/products', { phone: true });
    const button = screen.getByRole('button', { name: 'Menu' });
    for (const [name, search] of [
      ['Audio', '?cat=Audio'],
      ['Audio', '?cat=Audio'],
    ]) {
      await user.click(button);
      await user.click(await nav().findByRole('link', { name }));
      expect(router.state.location.search).toBe(search);
      expect(button).toHaveAttribute('aria-expanded', 'false');
      expect(button).toHaveFocus();
    }
  });

  it('closes when Tab goes on from the header to the page', async () => {
    startShopServer();
    const { user } = renderShop('/nowhere', { phone: true });
    const button = screen.getByRole('button', { name: 'Menu' });
    await user.click(button);
    screen.getByRole('link', { name: 'Cart, empty' }).focus();
    expect(button).toHaveAttribute('aria-expanded', 'true');
    await user.tab();
    expect(screen.getByRole('link', { name: 'Back to the front page' })).toHaveFocus();
    expect(button).toHaveAttribute('aria-expanded', 'false');
  });
});

describe('reading the catalogue', () => {
  it('keeps the old names until those of the new language are here', async () => {
    let answer = () => {};
    startShopServer({
      catalogue: async (language) => {
        if (language !== 'en') await new Promise<void>((resolve) => (answer = resolve));
        return catalogueIn(language);
      },
    });
    renderShop('/');
    await nav().findByRole('link', { name: 'Peripherals' });
    await act(() => i18n.changeLanguage('pt-BR'));
    const translated = within(await screen.findByRole('navigation', { name: 'Principal' }));
    expect(translated.getByRole('link', { name: 'Peripherals' })).toBeInTheDocument();
    answer();
    expect(await translated.findByRole('link', { name: 'Periféricos' })).toBeInTheDocument();
  });

  it.each([
    [422, 1],
    [503, 3],
  ])('after a %i asks %i time(s) in all', async (status, times) => {
    const fetch = vi.fn(async () => new Response('{}', { status }));
    vi.stubGlobal('fetch', fetch);
    renderShop('/products');
    await screen.findByRole('alert');
    expect(fetch).toHaveBeenCalledTimes(times);
  });
});

describe('the cart button', () => {
  it.each([
    [[], 'Cart, empty', null],
    [[1], 'Cart, 1 item', '1'],
    [[1, 12], 'Cart, 13 items', '13'],
  ])('with %j in the cart is named "%s"', async (cart, name, badge) => {
    startShopServer({ cart });
    giveName();
    renderShop('/');
    const link = await screen.findByRole('link', { name });
    expect(link).toHaveAttribute('href', '/cart');
    expect(link).toHaveTextContent(`Cart${badge ?? ''}`);
  });
});

describe('the chat dock', () => {
  beforeEach(giveName);

  it('is out of reach until opened, then takes the focus; closing gives it back', async () => {
    startShopServer();
    const { user } = renderShop('/');
    expect(dock()).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Close chat' })).not.toBeInTheDocument();
    expect(chatButton()).toHaveAttribute('aria-expanded', 'false');

    await user.click(chatButton());
    expect(dock()).toBeVisible();
    expect(chatButton()).toHaveAttribute('aria-controls', dock()!.id);
    expect(chatButton()).toHaveAttribute('aria-expanded', 'true');
    expect(within(dock()!).getByRole('heading')).toHaveFocus();

    await user.keyboard('{Escape}');
    expect(dock()).not.toBeInTheDocument();
    expect(chatButton()).toHaveFocus();

    await user.click(chatButton());
    await user.click(screen.getByRole('button', { name: 'Close chat' }));
    expect(dock()).not.toBeInTheDocument();
    expect(chatButton()).toHaveFocus();
  });

  it('stays the same open dock when the visitor moves to another page', async () => {
    startShopServer();
    const { user } = renderShop('/');
    await user.click(chatButton());
    const before = dock();
    await user.click(screen.getByRole('link', { name: 'Order' }));
    expect(screen.getByRole('heading', { name: 'Your order' })).toBeVisible();
    expect(dock()).toBe(before);
    expect(dock()).toBeVisible();
  });

  it('leaves the page usable on a PC and covers it on a phone', async () => {
    startShopServer();
    const pc = renderShop('/');
    await pc.user.click(chatButton());
    expect(screen.getByRole('main').closest('[inert]')).toBeNull();
    expect(screen.getByRole('banner').closest('[inert]')).toBeNull();
    cleanup();

    const phone = renderShop('/', { phone: true });
    expect(screen.getByRole('main').closest('[inert]')).toBeNull();
    await phone.user.click(chatButton());
    for (const behind of [
      document.getElementById('main')!,
      document.querySelector('.site-header')!,
      document.querySelector('.site-footer')!,
      document.querySelector('.skip')!,
      document.querySelector('.chat-launcher')!,
    ]) {
      expect(behind.closest('[inert]')).not.toBeNull();
    }
    expect(dock()!.closest('[inert]')).toBeNull();

    await phone.user.click(screen.getByRole('button', { name: 'Close chat' }));
    expect(document.querySelector('[inert]')).toBeNull();
    expect(chatButton()).toHaveFocus();
  });
});

describe('the chat dock on a phone', () => {
  beforeEach(giveName);

  async function openOnOrderPage() {
    startShopServer();
    const { user, router } = renderShop('/profile', { phone: true });
    await act(() => router.navigate('/order'));
    await user.click(chatButton());
    expect(dock()).toBeVisible();
    return { user, router };
  }

  it('closes with Back, and the page behind it is still the same', async () => {
    const { user, router } = await openOnOrderPage();
    await act(() => router.navigate(-1));
    expect(dock()).not.toBeInTheDocument();
    expect(router.state.location.pathname).toBe('/order');
    expect(chatButton()).toHaveFocus();

    await user.click(chatButton());
    await user.keyboard('{Escape}');
    expect(dock()).not.toBeInTheDocument();
    // Nothing of it is left: the next Back leaves the page.
    await act(() => router.navigate(-1));
    expect(router.state.location.pathname).toBe('/profile');
    expect(dock()).not.toBeInTheDocument();
  });

  it('is one step only, however often its buttons are tapped', async () => {
    const { router } = await openOnOrderPage();
    const close = screen.getByRole('button', { name: 'Close chat' });
    await act(async () => {
      close.click();
      close.click();
    });
    expect(dock()).not.toBeInTheDocument();
    expect(router.state.location.pathname).toBe('/order');
    const open = chatButton();
    await act(async () => {
      open.click();
      open.click();
    });
    expect(dock()).toBeVisible();
    await act(() => router.navigate(-1));
    expect(dock()).not.toBeInTheDocument();
  });

  it('does not open for the next visitor by an old step of the history', async () => {
    const { router } = await openOnOrderPage();
    await act(() => router.navigate(-1));
    // Known to the shop, or the session would end and close the chat by itself.
    const shop = new FakeShop(catalogueIn);
    shop.join('Eva', 'en', { participantId: 'p-2', token: 'tok-2' });
    serveShop(shop);
    saveParticipantSession({ participantId: 'p-2', token: 'tok-2', displayName: 'Eva', language: 'en' });
    await act(async () => {
      window.dispatchEvent(new StorageEvent('storage', { key: 'salesperson.participant' }));
    });
    await act(() => router.navigate(1));
    expect(router.state.location.state).toEqual({ chatFor: 'p-1' });
    expect(dock()).not.toBeInTheDocument();
    expect(loadParticipantSession()?.participantId).toBe('p-2');
  });
});

describe('moving to another page', () => {
  it('puts the focus on its heading, except while the visitor is in the chat', async () => {
    startShopServer();
    giveName();
    const { user, router } = renderShop('/');
    expect(document.body).toHaveFocus(); // the first page takes nothing
    await user.click(screen.getByRole('link', { name: 'Order' }));
    expect(screen.getByRole('heading', { level: 1, name: 'Your order' })).toHaveFocus();

    await user.click(chatButton());
    const chatHeading = within(dock()!).getByRole('heading');
    expect(chatHeading).toHaveFocus();
    await act(() => router.navigate('/profile'));
    await screen.findByRole('heading', { level: 1, name: 'Your profile' });
    expect(chatHeading).toHaveFocus();
  });
});

it('the skip link comes first and leads to the page', async () => {
  startShopServer();
  const { user } = renderShop('/');
  await user.tab();
  const skip = screen.getByRole('link', { name: 'Skip to content' });
  expect(skip).toHaveFocus();
  expect(document.querySelector(skip.getAttribute('href')!)).toBe(screen.getByRole('main'));
  expect(screen.getByRole('main')).toHaveAttribute('tabindex', '-1');
});
