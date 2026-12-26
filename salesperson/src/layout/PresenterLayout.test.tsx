// The presenter page keeps its own layout: the shop's name, its own headings,
// and none of the storefront's shell.
import { cleanup, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { savePresenterSession } from '../session/storage';
import { renderShop } from '../testing/shop';

beforeEach(() => {
  window.localStorage.clear();
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string) =>
      new Response(
        JSON.stringify(
          input.endsWith('/presenter/spend')
            ? {
                counting: true,
                total: 5.2,
                unknownCalls: 0,
                notices: [{ id: '5', total: 5.2, at: 1000, calls: null }],
              }
            : [],
        ),
        { status: 200 },
      ),
    ),
  );
});

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

describe('the presenter page', () => {
  it('is named Synthwire, in its own header and tab title, outside the storefront', () => {
    renderShop('/presenter');
    expect(within(screen.getByRole('banner')).getByText('Synthwire')).toBeVisible();
    expect(screen.queryByText('Storefront')).not.toBeInTheDocument();
    expect(document.title).toBe('Presenter — Synthwire');
    expect(screen.getByRole('heading', { level: 1, name: 'Presenter key' })).toBeVisible();
    expect(document.querySelector('.sw')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Chat' })).not.toBeInTheDocument();
    expect(vi.mocked(fetch)).not.toHaveBeenCalled();
  });

  it.each([
    ['en', 'Shop', { 'Browse catalog': '/products', Cart: '/cart', 'Order status': '/order', Profile: '/profile' }],
    ['pt-BR', 'Loja', { 'Ver catálogo': '/products', Carrinho: '/cart', 'Status do pedido': '/order', Perfil: '/profile' }],
  ])('in %s its four icons lead to the storefront pages', async (language, navName, links) => {
    await i18n.changeLanguage(language);
    renderShop('/presenter');
    const nav = within(screen.getByRole('navigation', { name: navName }));
    const found = nav.getAllByRole('link').map((a) => [a.getAttribute('aria-label'), a.getAttribute('href')]);
    expect(Object.fromEntries(found)).toEqual(links);
  });

  it('still shows the roster and the spending notice to a presenter', async () => {
    savePresenterSession({ token: 'ptok' });
    renderShop('/presenter');
    expect(await screen.findByRole('button', { name: 'Dismiss' })).toBeEnabled();
    expect(screen.getByRole('listitem')).toHaveTextContent('have passed US$5.');
    expect(screen.getByRole('heading', { level: 1, name: 'Participants' })).toBeVisible();
    expect(screen.getByRole('button', { name: 'Reset everyone' })).toBeEnabled();
  });
});
