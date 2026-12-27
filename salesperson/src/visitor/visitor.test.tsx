// A visitor from the first look to the end of the session, through the real pages:
// docs/plans/cyber-storefront.md §3.4 and §5.2 (AC-7, AC-4's clicks).
import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { FakeShop, type ShopAnswer, type ShopRequest } from '../testing/fakeShop';
import { type Intercept, catalogueIn, renderShop, serveShop } from '../testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

function open(path: string, intercept?: Intercept) {
  const shop = new FakeShop(catalogueIn);
  const requests = serveShop(shop, intercept);
  const page = renderShop(path);
  const sent = (route: string) => requests.filter(({ method, path: p }) => `${method} ${p}` === route);
  return { ...page, shop, requests, sent };
}

const isJoin = ({ path }: ShopRequest) => path === '/shop/api/session';
const isClick = ({ path }: ShopRequest) => path === '/shop/api/cart';
const addButton = () => screen.findByRole('button', { name: 'Add to cart' });
const chatButton = () => screen.getByRole('button', { name: 'Chat' });
const nameField = () => screen.findByRole('textbox', { name: 'Your name' });
const cartOf = (shop: FakeShop, i = 0) => Object.fromEntries(shop.visitors[i].cart);
const noDialog = () => waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());

describe('without a name', () => {
  it.each(['/', '/products', '/product/speaker', '/cart', '/order', '/profile'])(
    '%s asks for the catalogue only',
    async (path) => {
      const { requests } = open(path);
      await within(screen.getByRole('navigation', { name: 'Main' })).findByRole('link', { name: 'Peripherals' });
      await new Promise((resolve) => setTimeout(resolve, 2_500)); // longer than a poll
      expect(new Set(requests.map((request) => request.path))).toEqual(new Set(['/shop/api/catalog']));
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    },
  );
});

describe('the first "Add to cart"', () => {
  it('asks for a name, then adds what was chosen, with the new credential', async () => {
    const { shop, user, sent } = open('/product/speaker');
    await user.click(await screen.findByRole('button', { name: 'Increase quantity' }));
    await user.click(await addButton());
    expect(screen.getByRole('dialog', { name: 'What is your name?' })).toBeInTheDocument();
    expect(await nameField()).toHaveFocus();
    expect(sent('POST /shop/api/cart')).toEqual([]);

    await user.type(await nameField(), '  Ada {Enter}');
    expect(await screen.findByText('2 in your cart.')).toBeInTheDocument();
    await noDialog();
    expect(sent('POST /shop/api/session').map(({ body }) => body)).toEqual([
      { displayName: 'Ada', language: 'en' },
    ]);
    const [visitor] = shop.visitors;
    expect(sent('POST /shop/api/cart')).toMatchObject([
      {
        authorization: `Bearer ${visitor.participantId}.${visitor.token}`,
        body: { visit: visitor.visit, quantity: 2 },
      },
    ]);
    expect(cartOf(shop)).toEqual({ speaker: 2 });
    expect(screen.getByRole('link', { name: 'Cart, 2 items' })).toBeInTheDocument();

    // From now on without a question.
    await user.click(await addButton());
    expect(await screen.findByText('4 in your cart.')).toBeInTheDocument();
    expect(shop.visitors).toHaveLength(1);
  });

  it.each(['its button', 'the browser'])('is cancelled when %s closes the dialog', async (how) => {
    const { shop, user, sent } = open('/product/speaker');
    await user.click(await addButton());
    if (how === 'its button') await user.click(screen.getByRole('button', { name: 'Not now' }));
    else act(() => screen.getByRole<HTMLDialogElement>('dialog').close());
    await noDialog();
    expect(shop.visitors).toEqual([]);

    // A name given later, for something else, does not bring it back.
    await user.click(chatButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByRole('heading', { name: 'Chat with the salesperson' });
    await new Promise((resolve) => setTimeout(resolve, 1_500));
    expect(sent('POST /shop/api/cart')).toEqual([]);
  });

  it('is cancelled when the dialog is closed while the name is on its way', async () => {
    let answerJoin = () => {};
    const { shop, user, sent } = open('/product/speaker', (request, answer) =>
      isJoin(request)
        ? new Promise((resolve) => (answerJoin = () => resolve(answer())))
        : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    expect(await screen.findByRole('button', { name: 'One moment…' })).toBeInTheDocument();
    await user.keyboard('{Enter}'); // does not join twice
    await user.click(screen.getByRole('button', { name: 'Not now' }));
    answerJoin();
    await waitFor(() => expect(sent('GET /shop/api/state').length).toBeGreaterThan(0));
    expect(sent('POST /shop/api/session')).toHaveLength(1);
    expect(sent('POST /shop/api/cart')).toEqual([]);
    expect(cartOf(shop)).toEqual({});
  });

  it('shows the name that is on its way when the dialog is opened again', async () => {
    let answerJoin = () => {};
    const { shop, user, sent } = open('/product/speaker', (request, answer) =>
      isJoin(request)
        ? new Promise((resolve) => (answerJoin = () => resolve(answer())))
        : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await user.click(await screen.findByRole('button', { name: 'Not now' }));
    await noDialog();
    await user.click(await addButton());
    expect(await nameField()).toHaveValue('Ada');
    expect(screen.getByRole('button', { name: 'One moment…' })).toBeInTheDocument();
    answerJoin();
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
    expect(sent('POST /shop/api/session')).toHaveLength(1);
    expect(cartOf(shop)).toEqual({ speaker: 1 });
  });

  it('goes on by itself when the name is given in another tab', async () => {
    const { shop, user } = open('/product/speaker');
    await user.click(await addButton());
    const { participantId, token, displayName, language } = shop.join('Ada', 'en');
    const key = 'salesperson.participant';
    window.localStorage.setItem(key, JSON.stringify({ participantId, token, displayName, language }));
    act(() => void window.dispatchEvent(new StorageEvent('storage', { key })));
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
    await noDialog();
    expect(shop.visitors).toHaveLength(1);
  });

  it('uses the visitor of another tab that was faster', async () => {
    const { shop, user } = open('/product/speaker', (request, answer) => {
      if (!isJoin(request)) return undefined;
      const { participantId, token } = shop.join('Ada', 'en');
      window.localStorage.setItem(
        'salesperson.participant',
        JSON.stringify({ participantId, token, displayName: 'Ada', language: 'en' }),
      );
      return answer();
    });
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
    expect(cartOf(shop, 0)).toEqual({ speaker: 1 });
    expect(cartOf(shop, 1)).toEqual({});
  });
});

describe('the first opening of the chat', () => {
  it('asks for a name, then opens it', async () => {
    const { user } = open('/products');
    await user.click(chatButton());
    expect(chatButton()).toHaveAttribute('aria-expanded', 'false');
    await user.type(await nameField(), 'Ada{Enter}');
    expect(await screen.findByRole('heading', { name: 'Chat with the salesperson' })).toHaveFocus();
    expect(chatButton()).toHaveAttribute('aria-expanded', 'true');
  });

  it('leaves it closed when no name is given', async () => {
    const { user } = open('/products');
    await user.click(chatButton());
    await user.click(screen.getByRole('button', { name: 'Not now' }));
    await noDialog();
    expect(chatButton()).toHaveAttribute('aria-expanded', 'false');
  });
});

describe('a name that could not be given', () => {
  const lost = () => Promise.reject(new TypeError('Failed to fetch'));
  const CONNECTION = /could not reach the shop/;
  const GENERIC = /Something went wrong/;
  const NAME = /Enter a name of up to 60 characters/;

  // GAL-I01-D0011: each of these once passed in silence.
  it.each<[string, () => ShopAnswer | Promise<ShopAnswer>, RegExp]>([
    ['a lost connection', lost, CONNECTION],
    ['a 504', () => ({ status: 504, body: { error: 'dependency_timeout' } }), CONNECTION],
    ['a 503', () => ({ status: 503, body: { error: 'dependency_unavailable' } }), GENERIC],
    ['a shop without products', () => ({ status: 503, body: { error: 'demo_not_seeded' } }), GENERIC],
    ['a 500', () => ({ status: 500, body: null }), GENERIC],
    ['a 401', () => ({ status: 401, body: { error: 'invalid_token' } }), GENERIC],
    ['a 422 for the language', () => ({ status: 422, body: { error: 'validation_failed', field: 'language' } }), GENERIC],
    ['a 422 for the name', () => ({ status: 422, body: { error: 'validation_failed', field: 'displayName' } }), NAME],
  ])('says so after %s, and a second try finishes the action', async (_, failure, message) => {
    let failures = 1;
    const { shop, user } = open('/product/speaker', (request) =>
      isJoin(request) && failures-- > 0 ? failure() : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(within(screen.getByRole('dialog')).getByRole('alert')).toHaveTextContent(message);
    expect(await nameField()).toHaveValue('Ada');

    await user.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
    expect(cartOf(shop)).toEqual({ speaker: 1 });
  });

  it('because the browser is offline fails at once instead of waiting in silence', async () => {
    const onLine = vi.spyOn(window.navigator, 'onLine', 'get').mockReturnValue(false);
    act(() => void window.dispatchEvent(new Event('offline')));
    let isOffline = true;
    const { user } = open('/product/speaker', (request) =>
      isOffline && isJoin(request) ? lost() : undefined,
    );
    // The page itself was loaded before the connection went.
    onLine.mockReturnValue(true);
    act(() => void window.dispatchEvent(new Event('online')));
    await addButton();
    onLine.mockReturnValue(false);
    act(() => void window.dispatchEvent(new Event('offline')));

    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    expect(await screen.findByText(CONNECTION)).toBeInTheDocument();

    isOffline = false;
    onLine.mockRestore();
    act(() => void window.dispatchEvent(new Event('online')));
    await user.click(screen.getByRole('button', { name: 'Continue' }));
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
  });

  it('asks again for an empty name without a request, and takes the message back', async () => {
    const { user, sent } = open('/product/speaker');
    await user.click(await addButton());
    await user.type(await nameField(), '   {Enter}');
    expect(await screen.findByText(NAME)).toBeInTheDocument();
    expect(await nameField()).toHaveAccessibleDescription(NAME);
    expect(await nameField()).toHaveFocus();
    await user.type(await nameField(), 'A');
    expect(screen.queryByText(NAME)).not.toBeInTheDocument();
    expect(sent('POST /shop/api/session')).toEqual([]);
  });

  it('does not show the failure of last time in a dialog opened anew', async () => {
    const { user } = open('/product/speaker', (request) => (isJoin(request) ? lost() : undefined));
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText(CONNECTION);
    await user.click(screen.getByRole('button', { name: 'Not now' }));
    await user.click(await addButton());
    expect(await nameField()).toHaveValue('');
    expect(screen.queryByText(CONNECTION)).not.toBeInTheDocument();
  });
});

describe('the end of the session', () => {
  it('brings the visitor to the front page, in English, with the chat and the cart gone', async () => {
    const { router, shop, user, sent } = open('/product/speaker');
    await user.selectOptions(await screen.findByRole('combobox', { name: 'Language' }), 'es');
    await user.click(await screen.findByRole('button', { name: 'Agregar al carrito' }));
    await user.type(await screen.findByRole('textbox', { name: 'Tu nombre' }), 'Ada{Enter}');
    await screen.findByText('1 en tu carrito.');
    await user.click(screen.getByRole('button', { name: 'Chat' }));

    shop.resetEveryone();
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    expect(await screen.findByRole('link', { name: 'Cart, empty' })).toBeInTheDocument();
    expect(chatButton()).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(window.localStorage.getItem('salesperson.participant')).toBeNull();
    expect(window.localStorage.getItem('salesperson.language')).toBe('"en"');
    const polls = sent('GET /shop/api/state').length;
    await new Promise((resolve) => setTimeout(resolve, 2_500));
    expect(sent('GET /shop/api/state')).toHaveLength(polls);
  });

  it('noticed by another tab first brings this one to the front page too', async () => {
    const { router, shop, user } = open('/product/speaker');
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText('1 in your cart.');
    const key = 'salesperson.participant';
    window.localStorage.removeItem(key);
    act(() => void window.dispatchEvent(new StorageEvent('storage', { key })));
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    expect(shop.visitors).toHaveLength(1); // no 401 was needed
  });

  it('is not caused by a late refusal of the visitor before', async () => {
    let answerPut: (() => void) | undefined;
    const { router, shop, user } = open('/product/speaker', (request, answer) =>
      request.method === 'PUT'
        ? new Promise((resolve) => (answerPut = () => resolve(answer())))
        : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText('1 in your cart.');
    await user.selectOptions(screen.getByRole('combobox', { name: 'Language' }), 'es');
    await waitFor(() => expect(answerPut).toBeDefined());
    shop.resetEveryone();
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));

    await act(() => router.navigate('/product/speaker'));
    await user.click(await addButton());
    await user.type(await nameField(), 'Eva{Enter}');
    await screen.findByText('1 in your cart.');
    await act(async () => answerPut!());
    await new Promise((resolve) => setTimeout(resolve, 2_500)); // longer than a poll
    expect(router.state.location.pathname).toBe('/product/speaker');
    expect(screen.getByText('1 in your cart.')).toBeInTheDocument();
    expect(window.localStorage.getItem('salesperson.participant')).toContain('Eva');
  });

  it('does not come when another tab has a new visitor already', async () => {
    const { router, shop, user } = open('/product/speaker');
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText('1 in your cart.');
    shop.resetEveryone();
    const eva = shop.join('Eva', 'en');
    eva.cart.set('speaker', 3);
    const { participantId, token } = eva;
    // Without the `storage` event, as if this tab had missed it.
    window.localStorage.setItem(
      'salesperson.participant',
      JSON.stringify({ participantId, token, displayName: 'Eva', language: 'en' }),
    );
    expect(await screen.findByText('3 in your cart.')).toBeInTheDocument();
    expect(router.state.location.pathname).toBe('/product/speaker');
    expect(window.localStorage.getItem('salesperson.participant')).toContain('Eva');
  });

  it('drops the clicks that were waiting', async () => {
    let isDown = false;
    const { router, shop, user, sent } = open('/product/speaker', (request) =>
      isDown && isClick(request) ? { status: 503, body: { error: 'dependency_unavailable' } } : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText('1 in your cart.');
    isDown = true;
    await user.click(await addButton());
    expect(await screen.findByRole('button', { name: 'Adding…' })).toBeInTheDocument();
    shop.resetEveryone();
    await waitFor(() => expect(router.state.location.pathname).toBe('/'));
    const clicks = sent('POST /shop/api/cart').length;
    isDown = false;
    await new Promise((resolve) => setTimeout(resolve, 4_500)); // longer than the next pauses
    expect(sent('POST /shop/api/cart')).toHaveLength(clicks);
  });
});

describe('a reset made elsewhere', () => {
  it('empties the cart shown and refuses the click that was waiting', async () => {
    let isDown = false;
    const { shop, user } = open('/product/speaker', (request) =>
      isDown && isClick(request) ? { status: 503, body: { error: 'dependency_unavailable' } } : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText('1 in your cart.');
    isDown = true;
    await user.click(await addButton());
    await screen.findByRole('button', { name: 'Adding…' });
    shop.reset(shop.visitors[0]);
    expect(await screen.findByText(/Nothing was added to your cart/)).toBeInTheDocument();
    expect(screen.queryByText('1 in your cart.')).not.toBeInTheDocument();
    isDown = false;
    await user.click(await addButton());
    expect(await screen.findByText('1 in your cart.')).toBeInTheDocument();
    expect(cartOf(shop)).toEqual({ speaker: 1 });
  });
});

describe('"Nothing was added to your cart"', () => {
  it('is said once, not again on coming back to the product', async () => {
    const { router, user } = open('/product/speaker', (request) =>
      isClick(request) ? { status: 422, body: { error: 'validation_failed' } } : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await screen.findByText(/Nothing was added to your cart/);
    await act(() => router.navigate('/product/camera'));
    await screen.findByRole('heading', { level: 1, name: 'camera' });
    await act(() => router.navigate('/product/speaker'));
    await screen.findByRole('heading', { level: 1, name: 'speaker' });
    expect(screen.queryByText(/Nothing was added to your cart/)).not.toBeInTheDocument();
  });

  it('is still said when it was answered while the visitor was elsewhere', async () => {
    let answerClick: (() => void) | undefined;
    const { router, user } = open('/product/speaker', (request) =>
      isClick(request)
        ? new Promise((resolve) => {
            answerClick = () => resolve({ status: 422, body: { error: 'validation_failed' } });
          })
        : undefined,
    );
    await user.click(await addButton());
    await user.type(await nameField(), 'Ada{Enter}');
    await waitFor(() => expect(answerClick).toBeDefined());
    await act(() => router.navigate('/product/camera'));
    await screen.findByRole('heading', { level: 1, name: 'camera' });
    await act(async () => answerClick!());
    await act(() => router.navigate('/product/speaker'));
    expect(await screen.findByText(/Nothing was added to your cart/)).toBeInTheDocument();
  });
});
