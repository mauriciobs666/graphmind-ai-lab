import { act, cleanup, createEvent, fireEvent, screen, waitFor, within } from '@testing-library/react';
import type { UserEvent } from '@testing-library/user-event';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import type { FakeShop, FakeVisitor, ShopAnswer, ShopRequest } from '../testing/fakeShop';
import { dearerCatalogueIn, openAsVisitor } from '../testing/shop';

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
  opening.moment = 60;
});
afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

const ADDRESS = '12 Elm Street, Springfield, IL 62704';
function hasOrdered(shop: FakeShop, visitor: FakeVisitor) {
  visitor.address = ADDRESS;
  visitor.cart.set('mouse', 2);
  visitor.cart.set('speaker', 1);
  shop.placeOrder(visitor);
}
const isAdvance = ({ path }: ShopRequest) => path === '/shop/api/order/advance';
const button = (name: string) => screen.getByRole('button', { name });
const status = () => document.querySelector('.status')?.textContent;
const summary = () => screen.getByRole('complementary');
const CANCEL = { name: 'Cancel order' };
const KEEP = { name: 'No, keep the order' };
const YES = { name: 'Yes, cancel the order' };
const question = () => screen.queryByText(/^Cancel order order-\d+ for /);
const isOff = (name: string) => button(name).getAttribute('aria-disabled') === 'true';
const canAnswer = () => waitFor(() => expect(isOff(YES.name)).toBe(false), { timeout: 3_000 });
/** Presses "Cancel order"; the question is open then, and can be answered. */
async function askToCancel(user: UserEvent) {
  await user.click(await screen.findByRole('button', CANCEL));
  expect(question()).toBeInTheDocument();
  await canAnswer();
}
/** What the page says about the last change. */
const news = () => within(summary()).getAllByRole('status').at(-1);
/** The next order: another number and another total. */
function ordersAgain(shop: FakeShop, visitor: FakeVisitor) {
  const first = visitor.order!;
  visitor.cart.set('camera', 1);
  const second = shop.placeOrder(visitor);
  expect(second.orderId).not.toBe(first.orderId);
  expect(second.total).not.toBe(first.total);
  return second;
}
const later = () => act(() => new Promise((resolve) => setTimeout(resolve, 200))); // some polls

it('shows what was ordered, the totals and the status', async () => {
  const { visitor } = await openAsVisitor('/order', { before: hasOrdered });
  const lines = await screen.findByRole('list', { name: 'Items in your order' });
  await screen.findByRole('link', { name: 'The mouse' });
  const texts = within(lines).getAllByRole('listitem').map((line) => line.textContent);
  expect(texts[0]).toMatch(/The mouse\$40\.25 eachQuantity: × 2\$80\.50$/);
  expect(texts[1]).toMatch(/The speaker\$27\.50 eachQuantity: × 1\$27\.50$/);
  const facts = within(summary()).getAllByRole('definition').map((fact) => fact.textContent);
  expect(facts).toEqual([
    'Placed',
    visitor.order!.orderId,
    expect.stringContaining('2026'),
    '$108.00',
    '$15.00',
    '$123.00',
  ]);
});

it('names no address: the shop keeps none with the order, and the visitor\'s may be a later one', async () => {
  const { visitor } = await openAsVisitor('/order', { before: hasOrdered });
  await screen.findByText(visitor.order!.orderId);
  expect(screen.getByRole('main')).not.toHaveTextContent('Elm Street');
  visitor.address = '9 Oak Avenue, Springfield, IL 62704';
  await later();
  expect(screen.getByRole('main')).not.toHaveTextContent(/Oak Avenue|address/i);
});

it('keeps the prices of the order when the shop has raised its own', async () => {
  await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: () => ({ path }) =>
      path === '/shop/api/catalog' ? { status: 200, body: dearerCatalogueIn('en') } : undefined,
  });
  const mouse = (await screen.findByRole('link', { name: 'The mouse' })).closest('li')!;
  expect(mouse).toHaveTextContent('$40.25 each');
  expect(mouse).toHaveTextContent('$80.50');
});

it.each([
  ['en', 'Mar 5, 2026'],
  ['pt-BR', '5 de mar. de 2026'],
  ['es', '5 mar 2026'],
])('says when it was placed, not when it changed, in the visitor\'s language (%s)', async (language, date) => {
  await openAsVisitor('/order', {
    language,
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.placedAt = Date.UTC(2026, 2, 5, 12);
      visitor.order!.updatedAt = Date.UTC(2026, 3, 17, 12);
    },
  });
  await waitFor(() => expect(status()).toBeDefined());
  expect(summary()).toHaveTextContent(date);
});

it('says that there is none yet, and offers the shop', async () => {
  await openAsVisitor('/order');
  expect(await screen.findByText('You have no order yet.')).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Cancel order' })).not.toBeInTheDocument();
});

it('shows an order as soon as the agent has placed it', async () => {
  const { shop, visitor } = await openAsVisitor('/order');
  await screen.findByText('You have no order yet.');
  hasOrdered(shop, visitor);
  expect(await screen.findByText(visitor.order!.orderId)).toBeInTheDocument();
});

it('can be cancelled until it is shipped, and the focus is not lost with the button', async () => {
  const { user, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  await user.click(button(YES.name));
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect(question()).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Cancel order' })).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  expect(visitor.order!.status).toBe('cancelled');
  expect(requests.filter(isAdvance).map(({ body }) => body)).toEqual([
    { orderId: visitor.order!.orderId, transition: 'cancel' },
  ]);
  for (const name of ['Mark as shipped', 'Mark as delivered']) {
    expect(button(name)).toHaveAttribute('aria-disabled', 'true');
    await user.click(button(name));
  }
  expect(requests.filter(isAdvance)).toHaveLength(1);
});

it('goes to "shipped", then "delivered", with the demo controls apart from the customer\'s', async () => {
  const { user, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await screen.findByRole('button', { name: 'Cancel order' });
  const demo = screen.getByRole('region', { name: 'Demo controls' });
  expect(within(demo).queryByRole('button', { name: 'Cancel order' })).not.toBeInTheDocument();
  expect(button('Mark as delivered')).toHaveAttribute('aria-disabled', 'true');
  await user.click(within(demo).getByRole('button', { name: 'Mark as shipped' }));
  await waitFor(() => expect(status()).toBe('Shipped'));
  expect(screen.queryByRole('button', { name: 'Cancel order' })).not.toBeInTheDocument();
  await user.click(button('Mark as delivered'));
  await waitFor(() => expect(status()).toBe('Delivered'));
  expect(requests.filter(isAdvance).map(({ body }) => body)).toEqual([
    { orderId: visitor.order!.orderId, transition: 'fulfill' },
    { orderId: visitor.order!.orderId, transition: 'deliver' },
  ]);
});

it('is asked once by two clicks, also before the page has drawn the first', async () => {
  const { user, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  const yes = button(YES.name);
  act(() => {
    yes.click();
    yes.click();
  });
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect(requests.filter(isAdvance)).toHaveLength(1);
  expect(screen.queryByText(/had already changed/)).not.toBeInTheDocument();
});

it.each<[string, ShopAnswer | null, string]>([
  ['409', { status: 409, body: { error: 'order_transition_refused', status: 'fulfilled' } }, 'Your order had already changed.'],
  ['504', { status: 504, body: { error: 'dependency_timeout' } }, 'We could not confirm this change.'],
  ['no answer', null, 'We could not confirm this change.'],
  ['500', { status: 500, body: null }, 'Your order was not changed.'],
])('says what a %s means', async (_, answer, text) => {
  const { user } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: () => (request) =>
      isAdvance(request) ? (answer ?? Promise.reject(new TypeError('Failed to fetch'))) : undefined,
  });
  await askToCancel(user);
  await user.click(button(YES.name));
  expect(await screen.findByText(text, { exact: false })).toBeInTheDocument();
  expect(status()).toBe('Placed');
});

it.each([
  ['Cancel order', 'placed', 'Cancelled', '503'],
  ['Cancel order', 'placed', 'Cancelled', '500'],
  ['Cancel order', 'placed', 'Cancelled', '504'],
  ['Mark as shipped', 'placed', 'Shipped', '503'],
  ['Mark as shipped', 'placed', 'Shipped', '504'],
  ['Mark as delivered', 'fulfilled', 'Delivered', '503'],
  ['Mark as delivered', 'fulfilled', 'Delivered', '504'],
] as const)('"%s" on an order that is %s: once it is "%s", a %s is no failure', async (name, before, after, code) => {
  const { user } = await openAsVisitor('/order', {
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.status = before;
    },
    intercept: () => (request, answer) => {
      if (!isAdvance(request)) return undefined;
      answer();
      return { status: Number(code), body: { error: 'graph_unavailable' } };
    },
  });
  await user.click(await screen.findByRole('button', { name }));
  if (name === 'Cancel order') {
    await canAnswer();
    await user.click(button(YES.name));
  }
  await waitFor(() => expect(status()).toBe(after));
  await later();
  expect(news()).toBeEmptyDOMElement();
});

it.each([
  ['Mark as shipped', 'placed', 'Placed'],
  ['Mark as delivered', 'fulfilled', 'Shipped'],
] as const)('says of "%s" too that nothing was changed', async (name, before, shown) => {
  const { user } = await openAsVisitor('/order', {
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.status = before;
    },
    intercept: () => (request) =>
      isAdvance(request) ? { status: 503, body: { error: 'graph_unavailable' } } : undefined,
  });
  await user.click(await screen.findByRole('button', { name }));
  expect(await screen.findByText(/Your order was not changed/)).toBeInTheDocument();
  expect(status()).toBe(shown);
});

it('does not say "not changed" of an order that has changed meanwhile', async () => {
  const { user } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: (_, visitor) => (request) => {
      if (!isAdvance(request)) return undefined;
      visitor.order!.status = 'fulfilled'; // in another tab
      return { status: 503, body: { error: 'graph_unavailable' } };
    },
  });
  await askToCancel(user);
  await user.click(button(YES.name));
  await waitFor(() => expect(status()).toBe('Shipped'));
  await later();
  expect(summary()).not.toHaveTextContent('was not changed');
});

it.each([
  ['en', 'Cancel order', 'Cancel order # for $123.00? This cannot be undone.', 'No, keep the order', 'Yes, cancel the order'],
  ['pt-BR', 'Cancelar pedido', 'Cancelar o pedido #, no valor de $123.00? Isso não pode ser desfeito.', 'Não, manter o pedido', 'Sim, cancelar o pedido'],
  ['es', 'Cancelar pedido', '¿Cancelar el pedido #, por $123.00? Esto no se puede deshacer.', 'No, mantener el pedido', 'Sí, cancelar el pedido'],
])('asks first, and names the order as the page does; "no" comes first (%s)', async (language, name, text, no, yes) => {
  const { user, visitor, requests } = await openAsVisitor('/order', { language, before: hasOrdered });
  await user.click(await screen.findByRole('button', { name }));
  expect(screen.getByText(text.replace('#', visitor.order!.orderId))).toHaveFocus();
  expect(screen.queryByRole('button', { name })).not.toBeInTheDocument();
  await user.tab();
  expect(button(no)).toHaveFocus();
  await user.tab();
  expect(button(yes)).toHaveFocus();
  expect(requests.filter(isAdvance)).toEqual([]);
});

it.each<[string, (user: UserEvent) => Promise<unknown>]>([
  ['"no"', (user) => user.click(button(KEEP.name))],
  ['"no" from the keyboard', (user) => user.keyboard('{Tab}{Enter}')],
  ['Escape at once', (user) => user.keyboard('{Escape}')],
  ['Escape at "yes"', (user) => user.keyboard('{Tab}{Tab}{Escape}')],
])('changes nothing and asks nothing of the shop after %s', async (_, decline) => {
  const { user, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  await decline(user);
  expect(question()).not.toBeInTheDocument();
  expect(button('Cancel order')).toHaveFocus();
  await later();
  expect(requests.filter(isAdvance)).toEqual([]);
  expect(visitor.order!.status).toBe('placed');
  await askToCancel(user); // and it asks again
});

it('takes no answer in the first moment, from a second press for example, but Escape', async () => {
  opening.moment = 500;
  const { user, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await user.dblClick(await screen.findByRole('button', CANCEL));
  for (const { name } of [YES, KEEP]) {
    expect(isOff(name)).toBe(true);
    act(() => button(name).click());
    expect(question()).toBeInTheDocument();
  }
  await user.keyboard('{Escape}');
  expect(question()).not.toBeInTheDocument();
  // The next question has a first moment too.
  await askToCancel(user);
  await user.click(button(KEEP.name));
  await user.click(button('Cancel order'));
  expect(isOff(YES.name)).toBe(true);
  await later();
  expect(requests.filter(isAdvance)).toEqual([]);
});

it('begins that moment anew with every question', async () => {
  opening.moment = 500;
  const { user } = await openAsVisitor('/order', { before: hasOrdered });
  const wait = () => act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  await user.click(await screen.findByRole('button', CANCEL));
  await wait();
  await user.keyboard('{Escape}');
  await user.click(button('Cancel order'));
  await wait();
  expect(isOff(YES.name)).toBe(true);
});

/** The beginning of a press, with a browser's time: jsdom's is another clock. */
function pressDown(element: HTMLElement) {
  const event = createEvent.pointerDown(element);
  Object.defineProperty(event, 'timeStamp', { value: performance.now() });
  fireEvent(element, event);
}

it('takes no answer from a press that begins in the first moment and ends after it', async () => {
  opening.moment = 300;
  const { user, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await user.click(await screen.findByRole('button', CANCEL));
  for (const { name } of [YES, KEEP]) {
    pressDown(button(name));
    await canAnswer();
    fireEvent.click(button(name), { detail: 1 });
    await later();
    expect(question()).toBeInTheDocument();
    expect(requests.filter(isAdvance)).toEqual([]);
    await user.keyboard('{Escape}');
    await user.click(button('Cancel order'));
  }
  // Only that one. The keyboard has no press (its clicks have a `detail` of 0)…
  pressDown(button(KEEP.name));
  await canAnswer();
  fireEvent.click(button(KEEP.name), { detail: 0 });
  expect(question()).not.toBeInTheDocument();
  await user.click(button('Cancel order'));
  // …and some screen readers click without one.
  pressDown(button(YES.name));
  await canAnswer();
  fireEvent.click(button(YES.name), { detail: 1 });
  fireEvent.click(button(YES.name), { detail: 1 });
  await waitFor(() => expect(status()).toBe('Cancelled'));
});

it('changes nothing when the visitor leaves the page at the question', async () => {
  const { user, router, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  await act(() => router.navigate('/cart'));
  await act(() => router.navigate('/order'));
  expect(await screen.findByRole('button', CANCEL)).toBeInTheDocument();
  expect(question()).not.toBeInTheDocument();
  expect(requests.filter(isAdvance)).toEqual([]);
  expect(visitor.order!.status).toBe('placed');
});

it('says that it is cancelling, and what is on its way cannot be taken back', async () => {
  let answerNow = () => {};
  const { user, requests } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: () => (request, answer) =>
      isAdvance(request) ? new Promise((resolve) => (answerNow = () => resolve(answer()))) : undefined,
  });
  await askToCancel(user);
  await user.click(button(YES.name));
  expect(button('Cancelling…')).toHaveAttribute('aria-disabled', 'true');
  expect(button(KEEP.name)).toHaveAttribute('aria-disabled', 'true');
  await user.keyboard('{Escape}');
  await user.click(button(KEEP.name));
  await user.click(button('Cancelling…'));
  expect(question()).toBeInTheDocument();
  act(() => answerNow());
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect(requests.filter(isAdvance)).toHaveLength(1);
});

it('lets the visitor keep the order while the demo control ships it, and does not cancel then', async () => {
  const { user, requests } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: () => (request) => (isAdvance(request) ? new Promise(() => {}) : undefined),
  });
  await askToCancel(user);
  await user.click(button('Mark as shipped'));
  expect(button(YES.name)).toHaveAttribute('aria-disabled', 'true');
  await user.click(button(YES.name));
  await user.click(button(KEEP.name));
  expect(question()).not.toBeInTheDocument();
  expect(button('Cancel order')).toHaveAttribute('aria-disabled', 'true');
  await user.click(button('Cancel order'));
  expect(question()).not.toBeInTheDocument();
  expect(requests.filter(isAdvance)).toHaveLength(1);
});

it('still asks after a try that failed, so that it can be tried again', async () => {
  let tries = 0;
  const { user } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: () => (request) =>
      isAdvance(request) && (tries += 1) === 1
        ? { status: 503, body: { error: 'graph_unavailable' } }
        : undefined,
  });
  await askToCancel(user);
  await user.click(button(YES.name));
  expect(await screen.findByText(/Your order was not changed/)).toBeInTheDocument();
  expect(button(YES.name)).toHaveFocus();
  await user.click(button(YES.name));
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect(tries).toBe(2);
});

it('takes the question back when the order is shipped meanwhile', async () => {
  const { user, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  visitor.order!.status = 'fulfilled';
  await waitFor(() => expect(status()).toBe('Shipped'));
  expect(question()).not.toBeInTheDocument();
  expect(screen.queryByRole('button', YES)).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  expect(requests.filter(isAdvance)).toEqual([]);
});

it('takes the question back when there is a newer order, and asks about that one from then on', async () => {
  const { user, shop, visitor, requests } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  const first = visitor.order!;
  const second = ordersAgain(shop, visitor);
  expect(await screen.findByText(second.orderId)).toBeInTheDocument();
  expect(question()).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  expect(requests.filter(isAdvance)).toEqual([]);
  await askToCancel(user);
  expect(question()).toHaveTextContent(`Cancel order ${second.orderId} for $1,299.00?`);
  await user.click(button(YES.name));
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect([first.status, visitor.order!.status]).toEqual(['placed', 'cancelled']);
});

it.each([
  ['Cancel order', 'placed', 'cancel', 'Placed'],
  ['Mark as shipped', 'placed', 'fulfill', 'Placed'],
  ['Mark as delivered', 'fulfilled', 'deliver', 'Shipped'],
] as const)('"%s" means the order on the page, not a newer one', async (name, before, transition, shown) => {
  // The page has not read of the newer order yet.
  let isHeld = false;
  let lastRead: ShopAnswer | undefined;
  const { user, shop, visitor, requests } = await openAsVisitor('/order', {
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.status = before;
    },
    intercept: () => (request, answer) => {
      if (isAdvance(request)) isHeld = false;
      if (request.path !== '/shop/api/state') return undefined;
      if (!isHeld) lastRead = answer();
      return lastRead;
    },
  });
  await screen.findByRole('button', { name });
  const first = visitor.order!;
  isHeld = true;
  const second = ordersAgain(shop, visitor);
  second.status = before;
  await later();
  expect(screen.getByText(first.orderId)).toBeInTheDocument();

  await user.click(button(name));
  if (name === 'Cancel order') {
    await canAnswer();
    await user.click(button(YES.name));
  }
  expect(
    await screen.findByText('A newer order had already been placed, so nothing was changed.'),
  ).toBeInTheDocument();
  expect(requests.filter(isAdvance).map(({ body }) => body)).toEqual([
    { orderId: first.orderId, transition },
  ]);
  expect([first.status, visitor.order!.status]).toEqual([before, before]);
  // The present state: the newer order, and no question about the one before.
  expect(summary()).toHaveTextContent(second.orderId);
  expect(summary()).not.toHaveTextContent(first.orderId);
  expect(status()).toBe(shown);
  expect(question()).not.toBeInTheDocument();
  expect(document.body).not.toHaveFocus();

  // Pressed again, it is about the order that is shown now.
  await user.click(button(name));
  if (name === 'Cancel order') {
    expect(news()).toBeEmptyDOMElement(); // it was about the question before
    await canAnswer();
    await user.click(button(YES.name));
  }
  await waitFor(() => expect(status()).not.toBe(shown));
  expect(requests.filter(isAdvance).map(({ body }) => body).at(-1)).toEqual({
    orderId: second.orderId,
    transition,
  });
  expect(first.status).toBe(before);
});

it.each([
  ['pt-BR', 'Marcar como enviado', 'Um pedido mais novo já tinha sido feito, por isso nada foi alterado.'],
  ['es', 'Marcar como enviado', 'Ya se había hecho un pedido más reciente, así que no se cambió nada.'],
])('says so in the visitor\'s language (%s)', async (language, name, text) => {
  const { user } = await openAsVisitor('/order', {
    language,
    before: hasOrdered,
    intercept: (shop, visitor) => (request) => {
      if (isAdvance(request)) ordersAgain(shop, visitor);
      return undefined;
    },
  });
  await user.click(await screen.findByRole('button', { name }));
  expect(await screen.findByText(text)).toBeInTheDocument();
});

it('says nothing beside a newer order of a change that failed on the one before', async () => {
  const { user } = await openAsVisitor('/order', {
    before: hasOrdered,
    intercept: (shop, visitor) => (request) => {
      if (!isAdvance(request)) return undefined;
      ordersAgain(shop, visitor);
      return { status: 503, body: { error: 'graph_unavailable' } };
    },
  });
  await user.click(await screen.findByRole('button', { name: 'Mark as shipped' }));
  await waitFor(() => expect(summary()).toHaveTextContent('$1,299.00'));
  await later();
  expect(news()).toBeEmptyDOMElement();
});

it('leaves the focus in the chat when the order at the question changes elsewhere', async () => {
  const { user, shop, visitor } = await openAsVisitor('/order', { before: hasOrdered });
  await askToCancel(user);
  await user.click(screen.getByRole('button', { name: 'Chat' }));
  const field = await screen.findByRole('textbox');
  await user.click(field);
  const second = ordersAgain(shop, visitor);
  expect(await screen.findByText(second.orderId)).toBeInTheDocument();
  expect(question()).not.toBeInTheDocument();
  expect(field).toHaveFocus();
});

it('leaves the focus in the chat when the order changes elsewhere', async () => {
  const { user, visitor } = await openAsVisitor('/order', { before: hasOrdered });
  await user.click(screen.getByRole('button', { name: 'Chat' }));
  const field = await screen.findByRole('textbox');
  await user.click(field);
  visitor.order!.status = 'fulfilled';
  await waitFor(() => expect(status()).toBe('Shipped'));
  expect(field).toHaveFocus();
});

it('keeps the name and price of a product the shop no longer sells', async () => {
  await openAsVisitor('/order', {
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.lines[0] = { productId: 'walkman', name: 'Walkman', unitPrice: 7, quantity: 3, lineTotal: 21 };
    },
  });
  expect(await screen.findByRole('heading', { name: 'Walkman' })).toBeInTheDocument();
  expect(screen.queryByRole('link', { name: 'Walkman' })).not.toBeInTheDocument();
});

it.each([
  ['pt-BR', 'Enviado', 'Número do pedido'],
  ['es', 'Enviado', 'Número de pedido'],
])('is in the visitor\'s language (%s)', async (language, shipped, number) => {
  await openAsVisitor('/order', {
    language,
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.status = 'fulfilled';
    },
  });
  await waitFor(() => expect(status()).toBe(shipped));
  expect(summary()).toHaveTextContent(number);
  expect(summary()).toHaveTextContent('$123.00');
});
