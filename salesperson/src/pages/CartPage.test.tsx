// The cart page and its checkout, over a shop in memory. The rules of the clicks are in
// `src/cart/clickQueue.test.ts`, those of the checkout in `src/checkout/checkout.test.ts`.
import { focusManager } from '@tanstack/react-query';
import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { type ClickState, clickQueueOf } from '../cart/clickQueue';
import i18n from '../i18n/config';
import { FakeShop, type FakeVisitor, type ShopAnswer, type ShopRequest } from '../testing/fakeShop';
import {
  catalogueIn,
  dearerCatalogueIn,
  openAsVisitor,
  renderShop,
  serveShop,
} from '../testing/shop';

vi.mock('../api/polling', () => ({ POLL_INTERVAL_MS: 60 }));

beforeEach(() => window.localStorage.clear());
afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

const isClick = ({ path }: ShopRequest) => path === '/shop/api/cart';
const isState = ({ path }: ShopRequest) => path === '/shop/api/state';
const isCheckout = ({ path }: ShopRequest) => path === '/shop/api/checkout';
const NOT_FOUND: ShopAnswer = { status: 404, body: { error: 'unknown_product' } };

const button = (name: string | RegExp) => screen.getByRole('button', { name });
const line = (name: string) =>
  screen.getByRole('heading', { level: 2, name }).closest<HTMLElement>('li')!;
const summary = () => screen.getByRole('complementary', { name: 'Order summary' });
const amounts = () =>
  within(summary())
    .getAllByRole('definition')
    .map((amount) => amount.textContent);
const heading = () => screen.getByRole('heading', { level: 1 });
/** What the page says about products without a line. */
const news = () => screen.getByRole('main').querySelectorAll<HTMLElement>('.page__status')[1];
/** Longer than three polls. */
const pause = () => act(() => new Promise((resolve) => setTimeout(resolve, 400)));
const chat = () => screen.queryByRole('complementary', { name: 'Chat with the salesperson' });

const withCart = (cart: Record<string, number>) => (_: FakeShop, visitor: FakeVisitor) =>
  Object.entries(cart).forEach(([id, quantity]) => visitor.cart.set(id, quantity));

describe('the cart', () => {
  it('shows each line and the totals as the shop worked them out', async () => {
    await openAsVisitor('/cart', { before: withCart({ mouse: 2, speaker: 1 }) });
    const mouse = await screen.findByRole('link', { name: 'The mouse' });
    expect(mouse).toHaveAttribute('href', '/product/mouse');
    expect(line('The mouse')).toHaveTextContent('Peripherals');
    expect(line('The mouse')).toHaveTextContent('$40.25 each');
    expect(line('The mouse')).toHaveTextContent('$80.50');
    expect(within(line('The mouse')).getByRole('status', { name: 'Quantity of The mouse' })).toHaveTextContent('2');
    expect(line('The speaker')).toHaveTextContent('$27.50');
    expect(amounts()).toEqual(['$108.00', '$15.00', '$123.00']);
    expect(summary()).toHaveTextContent('Add $42.00 more for free shipping.');
    expect(screen.getByRole('link', { name: 'Continue shopping' })).toHaveAttribute('href', '/products');
    expect(document.title).toBe('Your cart — Synthwire');
  });

  it('has the prices the shop worked out the totals with, not those of the page\'s catalogue', async () => {
    await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => ({ path }) =>
        path === '/shop/api/catalog' ? { status: 200, body: dearerCatalogueIn('en') } : undefined,
    });
    await screen.findByRole('link', { name: 'The mouse' });
    expect(line('The mouse')).toHaveTextContent('$40.25 each');
    expect(line('The mouse')).toHaveTextContent('$80.50');
  });

  it('says when shipping is free', async () => {
    await openAsVisitor('/cart', { before: withCart({ camera: 1 }) });
    await screen.findByRole('link', { name: 'The camera' });
    expect(amounts()).toEqual(['$1,299.00', 'Free', '$1,299.00']);
    expect(summary()).toHaveTextContent('You get free shipping.');
    expect(summary()).not.toHaveTextContent('more for');
  });

  it('is empty, with a way to the products, also without a name and without asking for one', async () => {
    await openAsVisitor('/cart');
    expect(await screen.findByText('Your cart is empty.')).toBeInTheDocument();
    cleanup();
    window.localStorage.clear();
    const requests = serveShop(new FakeShop(catalogueIn));
    renderShop('/cart');
    expect(screen.getByText('Your cart is empty.')).toBeInTheDocument();
    expect(within(screen.getByRole('main')).getByRole('link', { name: 'Browse the shop' })).toHaveAttribute('href', '/products');
    expect(screen.queryByRole('button', { name: 'Checkout' })).not.toBeInTheDocument();
    expect(requests.some(({ path }) => path.endsWith('/state'))).toBe(false);
  });

  it('keeps showing the last cart while the shop cannot be reached, and says so', async () => {
    let isDown = false;
    await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => ({ path }) =>
        isDown && path === '/shop/api/state' ? Promise.reject(new TypeError('Failed to fetch')) : undefined,
    });
    await screen.findByRole('link', { name: 'The mouse' });
    isDown = true;
    expect(await screen.findByText(/this may be out of date/)).toBeInTheDocument();
    expect(line('The mouse')).toHaveTextContent('$80.50');
    isDown = false;
    await waitFor(() => expect(screen.queryByText(/out of date/)).not.toBeInTheDocument());
  });

  it('says so too when the shop does not answer at all', async () => {
    let isHanging = false;
    const { visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isHanging && isState(request) ? new Promise(() => {}) : undefined,
    });
    await screen.findByRole('link', { name: 'The mouse' });
    await pause();
    expect(screen.queryByText(/out of date/)).not.toBeInTheDocument();
    isHanging = true;
    visitor.cart.set('mouse', 5);
    expect(await screen.findByText(/this may be out of date/, undefined, { timeout: 5_000 })).toBeInTheDocument();
    expect(line('The mouse')).toHaveTextContent('$80.50');
    // A click is answered with the real cart.
    fireEvent.click(button('Increase quantity of The mouse'));
    await waitFor(() => expect(line('The mouse')).toHaveTextContent('$241.50'));
    isHanging = false;
    await waitFor(() => expect(screen.queryByText(/out of date/)).not.toBeInTheDocument());
  });

  it('does not call it out of date because the tab was in the background', async () => {
    await openAsVisitor('/cart', { before: withCart({ mouse: 2 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    try {
      act(() => focusManager.setFocused(false)); // no polls
      await pause();
      expect(screen.queryByText(/out of date/)).not.toBeInTheDocument();
    } finally {
      act(() => focusManager.setFocused(undefined));
    }
  });

  it('says "Loading…" until it has been read once, however long that takes', async () => {
    let answer = () => {};
    await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isState(request) ? new Promise((resolve) => (answer = () => resolve(undefined))) : undefined,
    });
    const status = () => screen.getByRole('main').querySelector('.page__status');
    await waitFor(() => expect(status()).toHaveTextContent(/^Loading…$/));
    await pause();
    expect(status()).toHaveTextContent(/^Loading…$/);
    answer();
    await screen.findByRole('link', { name: 'The mouse' });
    expect(screen.queryByText('Loading…')).not.toBeInTheDocument();
  });

  it.each([
    ['en', 'Your order was placed.', 'See your order'],
    ['pt-BR', 'O seu pedido foi feito.', 'Ver o seu pedido'],
    ['es', 'Tu pedido se realizó.', 'Ver tu pedido'],
  ])('says that it was ordered, with the way there, instead of "no longer in your cart" (%s)', async (language, text, link) => {
    const { shop, visitor } = await openAsVisitor('/cart', {
      language,
      before: (shop, visitor) => {
        visitor.cart.set('camera', 1);
        shop.placeOrder(visitor); // an earlier one
        withCart({ mouse: 2, speaker: 1 })(shop, visitor);
      },
    });
    await screen.findByRole('link', { name: 'The mouse' });
    expect(news()).toBeEmptyDOMElement();
    shop.placeOrder(visitor);
    await waitFor(() => expect(news()).toHaveTextContent(text));
    expect(news()!.children).toHaveLength(1);
    expect(within(news()!).getByRole('link', { name: link })).toHaveAttribute('href', '/order');
    expect(heading()).toHaveFocus();
  });

  it('says what else went, and what is taken out after the order', async () => {
    const { shop, visitor, user } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2, speaker: 1, camera: 1 }),
    });
    await screen.findByRole('link', { name: 'The mouse' });
    // Both between two polls.
    visitor.cart.delete('camera');
    shop.placeOrder(visitor);
    withCart({ mouse: 1, speaker: 1 })(shop, visitor); // clicked while the agent ordered
    await waitFor(() => expect(news()).toHaveTextContent('Your order was placed.'));
    expect(news()).toHaveTextContent('The camera is no longer in your cart.');
    expect(news()!.children).toHaveLength(2);
    await user.click(button('Remove The mouse'));
    await waitFor(() => expect(news()).toHaveTextContent(/^The mouse is no longer in your cart\.$/));
  });

  it('says that it was ordered also when some pieces are left', async () => {
    const { shop, visitor } = await openAsVisitor('/cart', { before: withCart({ mouse: 3 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    shop.placeOrder(visitor);
    visitor.cart.set('mouse', 1); // clicked while the agent ordered
    await waitFor(() => expect(news()).toHaveTextContent(/^Your order was placed\. See your order$/));
    expect(line('The mouse')).toBeInTheDocument();
  });

  it('is not said to be ordered when the order is there before the cart is empty', async () => {
    const { shop, visitor } = await openAsVisitor('/cart', { before: withCart({ mouse: 2 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    // The shop reads the cart first: an order placed right after that is with the old cart.
    shop.placeOrder(visitor);
    visitor.cart.set('mouse', 2);
    await pause();
    expect(news()).toBeEmptyDOMElement();
    visitor.cart.clear();
    await waitFor(() => expect(news()).toHaveTextContent(/^Your order was placed\. See your order$/));
  });

  it('forgets the order with a reset in another tab', async () => {
    const { shop, visitor } = await openAsVisitor('/cart', { before: withCart({ mouse: 2 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    shop.placeOrder(visitor);
    await waitFor(() => expect(news()).toHaveTextContent('Your order was placed.'));
    shop.reset(visitor);
    await waitFor(() => expect(news()).toBeEmptyDOMElement());
  });

  it('leaves the focus in the chat when the agent takes a product out', async () => {
    const { user, visitor } = await openAsVisitor('/cart', { before: withCart({ mouse: 2, speaker: 1 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    await user.click(button('Chat'));
    const field = await screen.findByRole('textbox');
    await user.click(field);
    visitor.cart.delete('mouse');
    expect(await screen.findByText('The mouse is no longer in your cart.')).toBeInTheDocument();
    expect(field).toHaveFocus();
  });

  it('does not say "empty" when it has never been read', async () => {
    await openAsVisitor('/cart', {
      intercept: () => ({ path }) =>
        path === '/shop/api/state' ? Promise.reject(new TypeError('Failed to fetch')) : undefined,
    });
    expect(await screen.findByText('No connection to the shop. Trying again…')).toBeInTheDocument();
    expect(screen.queryByText('Your cart is empty.')).not.toBeInTheDocument();
  });
});

describe('the buttons of a line', () => {
  it('change the quantity by one, on the line pressed', async () => {
    const { user, requests, visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2, speaker: 5 }),
    });
    await screen.findByRole('link', { name: 'The mouse' });
    await user.click(button('Increase quantity of The mouse'));
    await waitFor(() => expect(amounts()[0]).toBe('$258.25'));
    await user.click(button('Decrease quantity of The speaker'));
    await waitFor(() => expect(amounts()[0]).toBe('$230.75'));
    expect(requests.filter(isClick).map(({ body }) => body)).toEqual([
      expect.objectContaining({ productId: 'mouse', op: 'add', quantity: 1, visit: visitor.visit }),
      expect.objectContaining({ productId: 'speaker', op: 'remove', quantity: 1 }),
    ]);
    expect(button('Decrease quantity of The speaker')).toHaveFocus();
    expect(line('The speaker')).toBeInTheDocument();
    expect(news()).toBeEmptyDOMElement(); // it is still in the cart
  });

  it.each([
    ['Remove The mouse', 3],
    ['Decrease quantity of The mouse', 1],
  ])('"%s" takes the line out, says so, and moves the focus to the heading', async (name, quantity) => {
    const { user, visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: quantity, speaker: 1 }),
    });
    await screen.findByRole('link', { name: 'The mouse' });
    await user.click(button(name));
    expect(await screen.findByText('The mouse is no longer in your cart.')).toBeInTheDocument();
    expect(heading()).toHaveFocus();
    expect([...visitor.cart]).toEqual([['speaker', 1]]);
  });

  it('do nothing until the click before is answered', async () => {
    let answerIt = () => {};
    const { user, requests } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request, answer) =>
        isClick(request)
          ? new Promise((resolve) => (answerIt = () => resolve(answer())))
          : undefined,
    });
    await screen.findByRole('link', { name: 'The mouse' });
    await user.click(button('Increase quantity of The mouse'));
    for (const name of ['Increase quantity of The mouse', 'Decrease quantity of The mouse', 'Remove The mouse']) {
      expect(button(name)).toHaveAttribute('aria-disabled', 'true');
      await user.click(button(name));
    }
    answerIt();
    await waitFor(() => expect(amounts()[0]).toBe('$120.75'));
    expect(requests.filter(isClick)).toHaveLength(1);
  });

  it.each([
    ['en', 'Decrease quantity of The mouse', 'The quantity of The mouse was not changed.'],
    ['pt-BR', 'Remover The mouse', 'A quantidade de The mouse não foi alterada.'],
    ['es', 'Quitar The mouse', 'La cantidad de The mouse no se cambió.'],
  ])('say in their own words that nothing changed (%s)', async (language, name, text) => {
    const { user, router } = await openAsVisitor('/cart', {
      language,
      before: withCart({ mouse: 2, speaker: 1 }),
      intercept: () => (request) => (isClick(request) ? NOT_FOUND : undefined),
    });
    await screen.findByRole('link', { name: 'The mouse' });
    await user.click(button(name));
    await waitFor(() => expect(line('The mouse')).toHaveTextContent(text));
    expect(line('The speaker')).not.toHaveTextContent('The mouse');
    // Read once: it is gone when the visitor comes back.
    await router.navigate('/order');
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'The mouse' })).not.toBeInTheDocument());
    await router.navigate('/cart');
    await screen.findByRole('link', { name: 'The mouse' });
    expect(line('The mouse')).not.toHaveTextContent(text);
  });

  it('say what came of a click on another page', async () => {
    let refuse = () => {};
    const { user, router, requests } = await openAsVisitor('/product/speaker', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isClick(request) ? new Promise((resolve) => (refuse = () => resolve(NOT_FOUND))) : undefined,
    });
    await user.click(await screen.findByRole('button', { name: 'Add to cart' }));
    await router.navigate('/cart');
    await screen.findByRole('link', { name: 'The mouse' });
    await waitFor(() => expect(requests.filter(isClick)).toHaveLength(1));
    refuse();
    expect(await screen.findByText(/The quantity of The speaker was not changed/)).toBeInTheDocument();
  });
});

describe('a click that is not confirmed', () => {
  /** The queue gives up after half a minute, too long for a test. */
  async function openWith(state: ClickState) {
    const app = await openAsVisitor('/cart', { before: withCart({ mouse: 2, speaker: 1 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    const queue = clickQueueOf(app.queryClient);
    const states: Record<string, ClickState | undefined> = { mouse: state };
    vi.spyOn(queue, 'stateOf').mockImplementation((id) => states[id]);
    vi.spyOn(queue, 'productIds').mockReturnValue(['mouse']);
    const retry = vi.spyOn(queue, 'retry').mockImplementation(() => {
      states.mouse = 'sending';
      queue.endOtherVisits(app.visitor.visit); // tells the page
    });
    act(() => queue.endOtherVisits(app.visitor.visit));
    return { ...app, retry };
  }

  it('can be tried again, and the focus stays at the line', async () => {
    const { user, retry } = await openWith('unconfirmed');
    expect(line('The mouse')).toHaveTextContent('We could not confirm the change to The mouse.');
    await user.click(button('Try again'));
    expect(retry).toHaveBeenCalledExactlyOnceWith('mouse');
    expect(screen.queryByRole('button', { name: 'Try again' })).not.toBeInTheDocument();
    expect(button('Decrease quantity of The mouse')).toHaveFocus();
  });

  it('and was overtaken by a later one asks for a look at the quantity', async () => {
    await openWith('check-quantity');
    expect(line('The mouse')).toHaveTextContent('Please check the quantity of The mouse.');
    expect(line('The speaker')).not.toHaveTextContent('Please check');
  });
});

describe('"Checkout"', () => {
  it('opens the chat, where the agent speaks first; nothing is ordered', async () => {
    const { user, visitor, requests } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
    });
    await user.click(await screen.findByRole('button', { name: 'Checkout' }));
    expect(chat()).toBeVisible();
    await waitFor(() => expect(screen.getByRole('log')).toHaveTextContent('2 × The mouse: $80.50'));
    expect(screen.getByRole('log')).toHaveTextContent('Total: $95.50');
    expect(screen.getByRole('log')).not.toHaveTextContent('Ask me about any product');
    expect(requests.filter(isCheckout)).toHaveLength(1);
    expect(visitor.order).toBeNull();
    expect(visitor.cart.size).toBe(1);
  });

  it('is asked once for two presses in one go, and none is called a failure', async () => {
    const { requests } = await openAsVisitor('/cart', { before: withCart({ mouse: 2 }) });
    await screen.findByRole('link', { name: 'The mouse' });
    act(() => {
      fireEvent.click(button('Checkout'));
      fireEvent.click(button('Checkout'));
    });
    await within(await screen.findByRole('log')).findByText(/2 × /);
    await new Promise((resolve) => setTimeout(resolve, 200));
    expect(requests.filter(isCheckout)).toHaveLength(1);
    expect(within(chat()!).getByRole('status')).toBeEmptyDOMElement();
  });

  it('says in the chat what it waits for, and lets the visitor send nothing meanwhile', async () => {
    let answerIt = () => {};
    const { user, visitor, requests } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request, answer) =>
        isClick(request)
          ? new Promise((resolve) => (answerIt = () => resolve(answer())))
          : undefined,
    });
    await user.click(await screen.findByRole('button', { name: 'Increase quantity of The mouse' }));
    await user.click(button('Checkout'));
    const status = () => within(chat()!).getByRole('status');
    expect(status()).toHaveTextContent('your last change to the cart is being saved');
    expect(summary()).not.toHaveTextContent('is being saved'); // said once
    expect(button('Checkout')).toHaveAttribute('aria-disabled', 'true');
    await user.type(screen.getByRole('textbox'), 'yes{Enter}');
    expect(button('Send')).toHaveAttribute('aria-disabled', 'true');
    answerIt();
    await waitFor(() => expect(screen.getByRole('log')).toHaveTextContent('3 × The mouse'));
    // The "yes" was written before the question: it is not sent, and the chat says so.
    expect(status()).toHaveTextContent(/^Your message was not sent, because the chat was not ready yet/);
    expect(visitor.messages).toHaveLength(1);
    expect(requests.filter(({ path, method }) => method === 'POST' && path.endsWith('/messages'))).toEqual([]);
    expect(screen.getByRole('textbox')).toHaveValue('yes');
  });

  it('stays on the page when a change is not confirmed, and says what to do', async () => {
    const { user, requests, queryClient, visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
    });
    await screen.findByRole('button', { name: 'Checkout' });
    vi.spyOn(clickQueueOf(queryClient), 'productIds').mockReturnValue(['mouse']);
    vi.spyOn(clickQueueOf(queryClient), 'stateOf').mockReturnValue('unconfirmed');
    await user.click(button('Checkout'));
    expect(summary()).toHaveTextContent('Your last change to the cart is not confirmed');
    expect(chat()).not.toBeInTheDocument();
    expect(requests.filter(isCheckout)).toEqual([]);
    expect(visitor.messages).toEqual([]);
  });

  it('says in the chat that it failed, and "Try again" there starts it again', async () => {
    let isDown = true;
    const { user, visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isDown && isCheckout(request) ? { status: 503, body: { error: 'demo_not_seeded' } } : undefined,
    });
    await user.click(await screen.findByRole('button', { name: 'Checkout' }));
    expect(await screen.findByText(/Nothing was ordered/)).toBeInTheDocument();
    isDown = false;
    await user.click(within(chat()!).getByRole('button', { name: 'Try again' }));
    expect(chat()).toContainElement(document.activeElement as HTMLElement);
    await waitFor(() => expect(visitor.messages).toHaveLength(1));
    await waitFor(() => expect(screen.queryByText(/Nothing was ordered/)).not.toBeInTheDocument());
  });

  it('says that the salesperson was busy, and can be started again', async () => {
    let isBusy = true;
    const { user, visitor } = await openAsVisitor('/cart', {
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isBusy && isCheckout(request) ? { status: 409, body: { error: 'turn_in_progress' } } : undefined,
    });
    await user.click(await screen.findByRole('button', { name: 'Checkout' }));
    expect(await screen.findByText(/was still busy, so the checkout has not started/)).toBeInTheDocument();
    isBusy = false;
    await user.click(within(chat()!).getByRole('button', { name: 'Try again' }));
    await waitFor(() => expect(visitor.messages).toHaveLength(1));
  });

  it('says so in the visitor\'s language when the cart was ordered in another tab', async () => {
    const { user } = await openAsVisitor('/cart', {
      language: 'pt-BR',
      before: withCart({ mouse: 2 }),
      intercept: () => (request) =>
        isCheckout(request) ? { status: 409, body: { error: 'cart_empty', detail: '' } } : undefined,
    });
    await user.click(await screen.findByRole('button', { name: 'Finalizar compra' }));
    expect(await screen.findByText(/O seu carrinho está vazio/)).toBeInTheDocument();
    await user.type(screen.getByRole('textbox'), 'oi');
    expect(screen.queryByText(/O seu carrinho está vazio/)).not.toBeInTheDocument();
  });
});
