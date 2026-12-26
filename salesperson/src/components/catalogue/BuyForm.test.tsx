// Quantity and "Add to cart": what each answer of `useAddToCart` looks like.
import { cleanup, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import * as cart from '../../cart/useAddToCart';
import { realCatalogue } from '../../testing/realCatalogue';
import { renderShop, startShopServer } from '../../testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function openWith(state?: cart.AddToCartState) {
  const add = vi.fn();
  const retry = vi.fn();
  const hook = vi.spyOn(cart, 'useAddToCart');
  if (state) hook.mockReturnValue({ state, add, retry });
  const calls = startShopServer({ catalogue: realCatalogue });
  const { user } = renderShop('/product/usb-c-hub-7-in-1');
  const quantity = await screen.findByRole('spinbutton', { name: 'Quantity' });
  return { add, retry, hook, calls, user, quantity };
}
const button = (name: string) => screen.getByRole('button', { name });

describe('the quantity', () => {
  it('goes from 1 to 20 with the buttons and is what is added', async () => {
    const { add, hook, user, quantity } = await openWith('ready');
    expect(hook).toHaveBeenCalledWith('usb-c-hub-7-in-1');
    expect(quantity).toHaveValue(1);
    await user.click(button('Decrease quantity'));
    expect(quantity).toHaveValue(1);
    for (let i = 0; i < 25; i += 1) await user.click(button('Increase quantity'));
    expect(quantity).toHaveValue(20);
    await user.click(button('Decrease quantity'));
    await user.click(button('Add to cart'));
    expect(add.mock.calls).toEqual([[19]]);
  });

  it.each([
    ['', 1],
    ['0', 1],
    ['-3', 1],
    ['2.7', 2],
    ['50', 20],
  ])('typed as "%s" becomes %i, says so, and is not sent unseen', async (typed, corrected) => {
    const note = `The quantity is now ${corrected}: you can add 1 to 20 at a time.`;
    for (const way of ['click', 'Enter']) {
      const { add, user, quantity } = await openWith('ready');
      const send = () => (way === 'click' ? user.click(button('Add to cart')) : user.keyboard('{Enter}'));
      await user.clear(quantity);
      if (typed) await user.type(quantity, typed);
      await send(); // at once: nothing else is touched after typing
      expect(add).not.toHaveBeenCalled();
      expect(quantity).toHaveValue(corrected);
      expect(quantity).toHaveFocus();
      expect(screen.getByText(note, { exact: false })).toBeVisible();
      await send();
      expect(add.mock.calls).toEqual([[corrected]]);
      expect(screen.queryByText(note, { exact: false })).toBeNull();
      cleanup();
    }
  });

  it('typed within the limits goes out with the first click', async () => {
    const { add, user, quantity } = await openWith('ready');
    await user.clear(quantity);
    await user.type(quantity, '07');
    await user.click(button('Add to cart'));
    expect(add.mock.calls).toEqual([[7]]);
    expect(screen.queryByText(/The quantity is now/)).toBeNull();
  });
});

it('starts again at 1 on the next product', async () => {
  const { user } = await openWith('ready');
  await user.click(button('Increase quantity'));
  await user.click(screen.getByRole('link', { name: 'Portable SSD 1TB' }));
  await screen.findByRole('heading', { level: 1, name: 'Portable SSD 1TB' });
  expect(screen.getByRole('spinbutton', { name: 'Quantity' })).toHaveValue(1);
});

describe('"Add to cart"', () => {
  it.each(['sending', 'unconfirmed'] as const)('takes no click while "%s"', async (state) => {
    const { add, user, quantity } = await openWith(state);
    const submit = button(state === 'sending' ? 'Adding…' : 'Add to cart');
    for (const control of [submit, button('Increase quantity'), button('Decrease quantity')]) {
      expect(control).toHaveAttribute('aria-disabled', 'true');
      await user.click(control);
    }
    await user.type(quantity, '5{Enter}');
    expect(quantity).toHaveValue(1);
    expect(add).not.toHaveBeenCalled();
  });

  it('offers to send an unconfirmed change again', async () => {
    const { retry, user } = await openWith('unconfirmed');
    expect(screen.getByText(/We could not confirm this change/)).toBeVisible();
    await user.click(button('Try again'));
    expect(retry).toHaveBeenCalledOnce();
  });

  it('asks for a look at the quantity after an unconfirmed change was overtaken', async () => {
    const { add, user } = await openWith('check-quantity');
    expect(screen.getByText('Please check the quantity of USB-C Hub 7-in-1.')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    await user.click(button('Add to cart'));
    expect(add).toHaveBeenCalledOnce();
  });

  // Goes when the real `useAddToCart` arrives.
  it('until clicks can be sent, sends nothing and says that nothing was added', async () => {
    const { calls, user } = await openWith();
    const before = calls.length;
    await user.click(button('Add to cart'));
    expect(screen.getByText('Nothing was added to your cart. Please try again later.')).toBeVisible();
    expect(screen.queryByText(/in your cart/)).toBeNull();
    expect(screen.getByRole('link', { name: 'Cart, empty' })).toBeVisible();
    expect(calls).toHaveLength(before);
  });
});
