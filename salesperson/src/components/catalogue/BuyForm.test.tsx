// Quantity and "Add to cart": what each answer of `useAddToCart` looks like.
import { act, cleanup, screen } from '@testing-library/react';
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

async function openWith(state: cart.AddToCartState) {
  const add = vi.fn();
  const retry = vi.fn();
  const hook = vi.spyOn(cart, 'useAddToCart');
  hook.mockReturnValue({ state, add, retry });
  startShopServer({ catalogue: realCatalogue });
  const { user } = renderShop('/product/usb-c-hub-7-in-1');
  const quantity = await screen.findByRole('spinbutton', { name: 'Quantity' });
  return { add, retry, hook, user, quantity };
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
    const now = performance.now.bind(performance);
    let later = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => now() + later);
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
      later += 600; // time to read it
      await send();
      expect(add.mock.calls).toEqual([[corrected]]);
      expect(screen.queryByText(note, { exact: false })).toBeNull();
      cleanup();
    }
  });

  it.each(['dblClick', 'Enter twice'])('is not sent unseen by a %s either', async (way) => {
    const { add, user, quantity } = await openWith('ready');
    await user.clear(quantity);
    await user.type(quantity, '50');
    if (way === 'dblClick') await user.dblClick(button('Add to cart'));
    else await user.keyboard('{Enter}{Enter}');
    expect(quantity).toHaveValue(20);
    expect(screen.getByText(/The quantity is now 20/)).toBeVisible();
    expect(add).not.toHaveBeenCalled();
    await new Promise((resolve) => setTimeout(resolve, 650));
    await user.click(button('Add to cart'));
    expect(add.mock.calls).toEqual([[20]]);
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

describe('the note about a corrected quantity, on a phone', () => {
  /** `height` pixels are seen, from 10 down; the note ends at 400. */
  async function correctOn(height: number) {
    const phone = Object.assign(new EventTarget(), { height, offsetTop: 10, scale: 1 });
    vi.stubGlobal('visualViewport', phone);
    const { user, quantity } = await openWith('ready');
    const scrollBy = vi.fn();
    vi.stubGlobal('scrollBy', scrollBy);
    vi.spyOn(HTMLParagraphElement.prototype, 'getBoundingClientRect').mockReturnValue(
      new DOMRect(0, 340, 300, 60),
    );
    await user.clear(quantity);
    await user.type(quantity, '50{Enter}');
    const resizeTo = (next: number) => {
      phone.height = next;
      act(() => void phone.dispatchEvent(new Event('resize')));
    };
    return { user, quantity, scrollBy, resizeTo, phone };
  }

  it('comes above the open keyboard, by no more than it takes', async () => {
    const { scrollBy } = await correctOn(300);
    expect(scrollBy.mock.calls).toEqual([[0, 98]]);
  });

  it('comes above a keyboard that opens after it, once', async () => {
    const { scrollBy, resizeTo } = await correctOn(600);
    expect(scrollBy).not.toHaveBeenCalled(); // in view: the page stays where it is
    resizeTo(340);
    expect(scrollBy.mock.calls).toEqual([[0, 58]]);
    resizeTo(330);
    expect(scrollBy).toHaveBeenCalledOnce();
  });

  it('does not hold the page when only the address bar comes back', async () => {
    const { scrollBy, resizeTo } = await correctOn(450);
    resizeTo(390);
    expect(scrollBy).not.toHaveBeenCalled();
  });

  it('stays where it is when the phone is turned', async () => {
    const { scrollBy, resizeTo } = await correctOn(600);
    vi.stubGlobal('innerWidth', window.innerWidth - 300);
    resizeTo(300);
    expect(scrollBy).not.toHaveBeenCalled();
  });

  it('stays where it is when the visitor zooms in', async () => {
    const { scrollBy, resizeTo, phone } = await correctOn(600);
    phone.scale = 2;
    resizeTo(300);
    expect(scrollBy).not.toHaveBeenCalled();
    // A keyboard that opens afterwards still counts.
    phone.scale = 1;
    resizeTo(340);
    expect(scrollBy).toHaveBeenCalledOnce();
  });

  it('stays where it is when the keyboard opens for another field', async () => {
    const { quantity, scrollBy, resizeTo } = await correctOn(600);
    const other = document.body.appendChild(document.createElement('textarea')); // the chat's
    other.focus();
    resizeTo(300);
    expect(scrollBy).not.toHaveBeenCalled();
    other.remove();
    quantity.focus();
    resizeTo(300);
    expect(scrollBy).toHaveBeenCalledOnce();
  });

  it('is left alone once the visitor types again', async () => {
    const { user, quantity, scrollBy, resizeTo } = await correctOn(600);
    await user.type(quantity, '{Backspace}');
    resizeTo(300);
    expect(scrollBy).not.toHaveBeenCalled();
  });

  it('comes into view once when a second quantity was corrected too', async () => {
    const { user, quantity, scrollBy, resizeTo } = await correctOn(600);
    await user.type(quantity, '{Backspace}50{Enter}');
    resizeTo(300);
    expect(scrollBy).toHaveBeenCalledOnce();
  });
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
    expect(button('Add to cart')).toHaveFocus(); // "Try again" is about to disappear
  });

  it('asks for a look at the quantity after an unconfirmed change was overtaken', async () => {
    const { add, user } = await openWith('check-quantity');
    expect(screen.getByText('Please check the quantity of USB-C Hub 7-in-1.')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull();
    await user.click(button('Add to cart'));
    expect(add).toHaveBeenCalledOnce();
  });
});
