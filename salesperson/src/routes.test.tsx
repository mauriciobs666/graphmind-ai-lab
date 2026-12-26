// The route table: every URL of the shop, what it shows, and in which layout.
import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from './i18n/config';
import { loadParticipantSession, saveParticipantSession } from './session/storage';
import { renderShop, startShopServer } from './testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

const PAGES: Array<[path: string, headings: Record<string, string>, title: string]> = [
  [
    '/',
    {
      en: 'Hardware for the night shift.',
      'pt-BR': 'Hardware para o turno da noite.',
      es: 'Hardware para el turno de noche.',
    },
    'Synthwire — hardware for the night shift',
  ],
  [
    '/products',
    { en: 'All gear', 'pt-BR': 'Todos os produtos', es: 'Todos los productos' },
    'All gear — Synthwire',
  ],
  ['/product/mouse', { en: 'mouse', 'pt-BR': 'mouse', es: 'mouse' }, 'mouse — Synthwire'],
  ['/cart', { en: 'Your cart', 'pt-BR': 'Seu carrinho', es: 'Tu carrito' }, 'Your cart — Synthwire'],
  ['/order', { en: 'Your order', 'pt-BR': 'Seu pedido', es: 'Tu pedido' }, 'Your order — Synthwire'],
  [
    '/profile',
    { en: 'Your profile', 'pt-BR': 'Seu perfil', es: 'Tu perfil' },
    'Your profile — Synthwire',
  ],
  [
    '/nowhere/at/all',
    { en: 'Signal lost.', 'pt-BR': 'Sinal perdido.', es: 'Señal perdida.' },
    'Page not found — Synthwire',
  ],
];

describe.each(PAGES)('the storefront page %s', (path, headings, title) => {
  it('shows its heading inside the shop layout, with its own tab title', async () => {
    startShopServer();
    renderShop(path);
    const main = screen.getByRole('main');
    expect(await within(main).findByRole('heading', { level: 1, name: headings.en })).toBeVisible();
    expect(screen.getByRole('banner')).toHaveTextContent('Synthwire');
    expect(screen.getByRole('contentinfo')).toHaveTextContent('Synthwire');
    expect(document.title).toBe(title);
  });

  it('is in the language chosen, and says so to the browser', async () => {
    startShopServer();
    renderShop(path);
    for (const language of ['pt-BR', 'es']) {
      await act(() => i18n.changeLanguage(language));
      expect(
        await screen.findByRole('heading', { level: 1, name: headings[language] }),
      ).toBeVisible();
      expect(document.documentElement.lang).toBe(language);
    }
  });

  it('asks for nothing that needs a name while the visitor has not given one', async () => {
    const calls = startShopServer();
    renderShop(path);
    const menu = within(screen.getByRole('navigation', { name: 'Main' }));
    await menu.findByRole('link', { name: 'Peripherals' });
    expect(calls).toEqual([['/shop/api/catalog?language=en', null]]);
  });
});

it('a page that does not exist leads back to the front page', async () => {
  startShopServer();
  const { router, user } = renderShop('/nowhere');
  await user.click(screen.getByRole('link', { name: 'Back to the front page' }));
  expect(router.state.location.pathname).toBe('/');
});

it('a refused credential ends the session on the front page', async () => {
  startShopServer({ refuseCredentials: true });
  saveParticipantSession({
    participantId: 'p-1',
    token: 'tok-1',
    displayName: 'Ada',
    language: 'en',
  });
  const { router } = renderShop('/order');
  await waitFor(() => expect(router.state.location.pathname).toBe('/'));
  expect(loadParticipantSession()).toBeNull();
});
