// The language menu: docs/plans/cyber-storefront.md §3.4 and §5.2 (AC-8).
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n, { SUPPORTED_LOCALES, localeResources } from '../i18n/config';
import { FakeShop, type ShopRequest } from '../testing/fakeShop';
import { type Intercept, catalogueIn, renderShop, serveShop } from '../testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

/** The shop, with a visitor who has a name unless `hasName` is false. */
function open({ hasName = true, intercept }: { hasName?: boolean; intercept?: Intercept } = {}) {
  const shop = new FakeShop(catalogueIn);
  const requests = serveShop(shop, intercept);
  const visitor = shop.join('Ada', 'en');
  if (hasName) {
    const { participantId, token, displayName, language } = visitor;
    window.localStorage.setItem(
      'salesperson.participant',
      JSON.stringify({ participantId, token, displayName, language }),
    );
  }
  const page = renderShop('/product/speaker');
  const puts = () => requests.filter(isPut).map(({ body }) => body);
  return { ...page, shop, visitor, puts };
}

const isPut = ({ method }: ShopRequest) => method === 'PUT';
const menu = () => within(screen.getByRole('banner')).getByRole<HTMLSelectElement>('combobox');
const stored = () => window.localStorage.getItem('salesperson.language');
const pageIsIn = (language: string) =>
  waitFor(() => expect(document.documentElement).toHaveAttribute('lang', language));

describe('without a name', () => {
  it('changes the page at once, keeps the choice, and sends it with the name', async () => {
    const { shop, user, puts } = open({ hasName: false });
    expect(menu()).toHaveValue('en');
    expect(menu()).toHaveAccessibleName('Language');
    expect(within(menu()).getAllByRole('option').map((option) => option.textContent)).toEqual([
      'English',
      'Português (Brasil)',
      'Español',
    ]);
    await user.selectOptions(menu(), 'pt-BR');
    await pageIsIn('pt-BR');
    expect(stored()).toBe('"pt-BR"');
    expect(puts()).toEqual([]);

    await user.click(await screen.findByRole('button', { name: 'Adicionar ao carrinho' }));
    await user.type(await screen.findByRole('textbox', { name: 'Seu nome' }), 'Ada{Enter}');
    await screen.findByText('1 no seu carrinho.');
    expect(shop.visitors.at(-1)).toMatchObject({ language: 'pt-BR' });
    expect(menu()).toHaveValue('pt-BR');
  });
});

describe('with a name', () => {
  it('changes the language on the server, then the page', async () => {
    let answerPut = () => {};
    const { user, visitor, puts } = open({
      intercept: (request, answer) =>
        isPut(request) ? new Promise((resolve) => (answerPut = () => resolve(answer()))) : undefined,
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    await waitFor(() => expect(puts()).toEqual([{ language: 'es' }]));
    expect(menu()).toHaveValue('es');
    expect(document.documentElement).toHaveAttribute('lang', 'en');
    answerPut();
    await pageIsIn('es');
    expect(visitor.language).toBe('es');
    expect(stored()).toBe('"es"');

    await user.selectOptions(menu(), 'pt-BR');
    await waitFor(() => expect(puts()).toHaveLength(2));
    answerPut();
    await pageIsIn('pt-BR');
    expect(visitor.language).toBe('pt-BR');
  });

  it('goes on from the language chosen, not from the one before, while the server answers', async () => {
    const { visitor, puts } = open({
      intercept: (request, answer) =>
        isPut(request)
          ? new Promise((resolve) => setTimeout(() => resolve(answer()), 600))
          : undefined,
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    // What an arrow key does to a closed menu.
    const next = () => {
      menu().selectedIndex += 1;
      fireEvent.change(menu());
    };
    next();
    await waitFor(() => expect(menu()).toHaveValue('pt-BR'));
    next();
    await waitFor(() => expect(menu()).toHaveValue('es'));
    expect(visitor.language).toBe('en'); // both before the first answer
    const seen: string[] = [];
    const watch = setInterval(() => seen.push(menu().value), 10);
    await pageIsIn('es');
    clearInterval(watch);
    expect(new Set(seen)).toEqual(new Set(['es'])); // never back
    expect(puts()).toEqual([{ language: 'pt-BR' }, { language: 'es' }]);
    expect(visitor.language).toBe('es');
  });

  it('never shows the old one again, not for one drawing', async () => {
    const { user } = open();
    await screen.findByRole('button', { name: 'Add to cart' });
    const seen: (string | null)[] = [];
    const watch = new MutationObserver((changes) => seen.push(...changes.map((c) => c.oldValue)));
    watch.observe(menu().parentElement!, {
      characterData: true,
      characterDataOldValue: true,
      subtree: true,
    });
    await user.selectOptions(menu(), 'es');
    await pageIsIn('es');
    await waitFor(() => expect(menu()).toHaveAttribute('aria-busy', 'false'));
    watch.disconnect();
    expect(seen.filter((text) => text === 'EN' || text === 'ES')).toEqual(['EN']);
  });

  it('follows a change made in another tab', async () => {
    const { visitor } = open();
    await screen.findByRole('button', { name: 'Add to cart' });
    visitor.language = 'es';
    await pageIsIn('es');
    expect(menu()).toHaveValue('es');
    expect(stored()).toBe('"es"');
  });

  it('is not turned back by a /state sent before the change', async () => {
    let isHeld = false;
    let answerPoll = () => {};
    const { user } = open({
      intercept: ({ path }, answer) => {
        if (!isHeld || path !== '/shop/api/state') return undefined;
        isHeld = false;
        const old = answer();
        return new Promise((resolve) => (answerPoll = () => resolve(old)));
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    isHeld = true;
    await waitFor(() => expect(isHeld).toBe(false));
    await user.selectOptions(menu(), 'es');
    await pageIsIn('es');
    const seen: string[] = [];
    i18n.on('languageChanged', (language) => seen.push(language));
    await act(async () => answerPoll());
    await new Promise((resolve) => setTimeout(resolve, 300));
    expect(seen).toEqual([]);
  });

  it('says that a change failed, and can repeat it', async () => {
    let failures = 1;
    const { user, visitor } = open({
      intercept: (request) => {
        if (isPut(request) && failures-- > 0) throw new TypeError('Failed to fetch');
        return undefined;
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    expect(await screen.findByText('The language could not be changed.')).toBeInTheDocument();
    expect(menu()).toHaveValue('en');
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(menu()).toHaveFocus(); // the button is gone
    await pageIsIn('es');
    expect(menu()).toHaveFocus();
    expect(visitor.language).toBe('es');
    expect(screen.queryByRole('button', { name: 'Intentar de nuevo' })).not.toBeInTheDocument();
  });

  it('shows no failure when the change arrived and only its answer was lost', async () => {
    const { user } = open({
      intercept: (request, answer) => {
        if (!isPut(request)) return undefined;
        answer();
        return { status: 504, body: { error: 'dependency_timeout' } };
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    await pageIsIn('es');
    expect(screen.queryByText('No se pudo cambiar el idioma.')).not.toBeInTheDocument();
  });

  it('does not bring that failure back when another tab changes the language', async () => {
    const { user, visitor } = open({
      intercept: (request, answer) => {
        if (!isPut(request)) return undefined;
        answer();
        return { status: 504, body: { error: 'dependency_timeout' } };
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    await pageIsIn('es');
    await waitFor(() => expect(menu()).toHaveAttribute('aria-busy', 'false'));
    visitor.language = 'pt-BR';
    await pageIsIn('pt-BR');
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(within(screen.getByRole('banner')).queryByRole('alert')).not.toBeInTheDocument();
  });

  it('can close the message', async () => {
    const { user } = open({
      intercept: (request) =>
        isPut(request) ? { status: 409, body: { error: 'turn_in_progress' } } : undefined,
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    await screen.findByText('The language could not be changed.');
    await user.click(screen.getByRole('button', { name: 'Close message' }));
    expect(menu()).toHaveFocus();
    expect(screen.queryByText('The language could not be changed.')).not.toBeInTheDocument();
  });
});

describe('once the visitor has written to the agent', () => {
  it('is fixed, says why, and opens again after a reset', async () => {
    const { shop, visitor } = open();
    await screen.findByRole('button', { name: 'Add to cart' });
    expect(within(menu()).getByRole('option', { name: 'Español' })).toBeEnabled();
    shop.say(visitor, 'user', 'hi');
    await waitFor(() => expect(within(menu()).getByRole('option', { name: 'Español' })).toBeDisabled());
    expect(within(menu()).getByRole('option', { name: 'English' })).toBeEnabled();
    expect(within(menu()).getByRole('group', { name: /Fixed since your first chat message/ })).toBeInTheDocument();
    shop.reset(visitor);
    await waitFor(() => expect(within(menu()).getByRole('option', { name: 'Español' })).toBeEnabled());
  });

  it('says so when the message came just before the change, from another tab', async () => {
    const { shop, user, visitor } = open({
      intercept: (request) => {
        if (isPut(request)) shop.say(visitor, 'user', 'hi');
        return undefined;
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    expect(await screen.findByText(/Fixed since your first chat message/, { selector: 'p' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Try again' })).not.toBeInTheDocument();
    expect(within(menu()).getByRole('option', { name: 'Español' })).toBeDisabled();
    expect(document.documentElement).toHaveAttribute('lang', 'en');
    // Longer than a poll: it goes only when it is no longer true.
    await new Promise((resolve) => setTimeout(resolve, 2_500));
    expect(screen.getByText(/Fixed since your first chat message/, { selector: 'p' })).toBeInTheDocument();
    shop.reset(visitor);
    await waitFor(() => expect(within(menu()).getByRole('option', { name: 'Español' })).toBeEnabled());
    const refusal = () => screen.queryByText(/Fixed since your first chat message/, { selector: 'p' });
    expect(refusal()).not.toBeInTheDocument();
    // Nor does it come back with the next conversation.
    shop.say(visitor, 'user', 'hi');
    await waitFor(() => expect(within(menu()).getByRole('option', { name: 'Español' })).toBeDisabled());
    expect(refusal()).not.toBeInTheDocument();
  });

  it('says so also before the first /state', async () => {
    const { user } = open({
      intercept: (request) => {
        if (isPut(request)) return { status: 409, body: { error: 'language_locked', language: 'en' } };
        return request.path === '/shop/api/state' ? new Promise(() => {}) : undefined;
      },
    });
    await screen.findByRole('button', { name: 'Add to cart' });
    await user.selectOptions(menu(), 'es');
    expect(await screen.findByText(/Fixed since your first chat message/, { selector: 'p' })).toBeInTheDocument();
  });
});

describe('the language of the last visit', () => {
  it.each([
    ['"es"', 'es'],
    ['"fr"', 'en'],
    ['{', 'en'],
  ])('%s starts the shop in %s', async (kept, language) => {
    window.localStorage.setItem('salesperson.language', kept);
    vi.resetModules();
    vi.spyOn(i18n, 'isInitialized', 'get').mockReturnValue(false);
    const init = vi.spyOn(i18n, 'init').mockResolvedValue(i18n.t);
    await import('../i18n/config');
    expect(init).toHaveBeenCalledWith(expect.objectContaining({ lng: language }));
    vi.restoreAllMocks();
  });
});

it('every language has the same texts', () => {
  const keys = (texts: unknown, path = ''): string[] =>
    Object.entries(texts as object).flatMap(([key, text]) =>
      typeof text === 'string' ? [path + key] : keys(text, `${path}${key}.`),
    );
  const english = keys(localeResources.en).sort();
  for (const language of SUPPORTED_LOCALES) {
    expect(keys(localeResources[language]).sort(), language).toEqual(english);
  }
});
