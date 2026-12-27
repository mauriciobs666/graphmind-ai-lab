import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import type { FakeShop, FakeVisitor, ShopAnswer, ShopRequest } from '../testing/fakeShop';
import { openAsVisitor } from '../testing/shop';

vi.mock('../api/polling', () => ({ POLL_INTERVAL_MS: 60 }));

beforeEach(() => window.localStorage.clear());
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

it('shows what was ordered, the totals, the address and the status', async () => {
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
    ADDRESS,
    '$108.00',
    '$15.00',
    '$123.00',
  ]);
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
  await user.click(await screen.findByRole('button', { name: 'Cancel order' }));
  await waitFor(() => expect(status()).toBe('Cancelled'));
  expect(screen.queryByRole('button', { name: 'Cancel order' })).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  expect(visitor.order!.status).toBe('cancelled');
  expect(requests.filter(isAdvance).map(({ body }) => body)).toEqual([{ transition: 'cancel' }]);
  for (const name of ['Mark as shipped', 'Mark as delivered']) {
    expect(button(name)).toHaveAttribute('aria-disabled', 'true');
    await user.click(button(name));
  }
  expect(requests.filter(isAdvance)).toHaveLength(1);
});

it('goes to "shipped", then "delivered", with the demo controls apart from the customer\'s', async () => {
  const { user, requests } = await openAsVisitor('/order', { before: hasOrdered });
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
    { transition: 'fulfill' },
    { transition: 'deliver' },
  ]);
});

it('is asked once by two clicks, also before the page has drawn the first', async () => {
  const { requests } = await openAsVisitor('/order', { before: hasOrdered });
  const cancel = await screen.findByRole('button', { name: 'Cancel order' });
  act(() => {
    cancel.click();
    cancel.click();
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
  await user.click(await screen.findByRole('button', { name: 'Cancel order' }));
  expect(await screen.findByText(text, { exact: false })).toBeInTheDocument();
  expect(status()).toBe('Placed');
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
  ['pt-BR', 'Enviado', 'Endereço de entrega'],
  ['es', 'Enviado', 'Dirección de entrega'],
])('is in the visitor\'s language (%s)', async (language, shipped, address) => {
  await openAsVisitor('/order', {
    language,
    before: (shop, visitor) => {
      hasOrdered(shop, visitor);
      visitor.order!.status = 'fulfilled';
    },
  });
  await waitFor(() => expect(status()).toBe(shipped));
  expect(summary()).toHaveTextContent(address);
  expect(summary()).toHaveTextContent('$123.00');
});
