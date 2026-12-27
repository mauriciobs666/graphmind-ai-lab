// The product page's "Add to cart", seen from the page. The page draws `state`
// and calls `add` and `retry`; it knows nothing about names, requests or
// repeats (`./useCartClicks`, `./clickQueue`).
//
// How many pieces are in the cart is not part of this: the page reads that from
// `/state`, so it only ever reports what the server has confirmed.
import { useQueryClient } from '@tanstack/react-query';
import { useEffect } from 'react';
import { type ClickState, clickQueueOf } from './clickQueue';
import { type CartClicks, MAX_PER_CLICK, useCartClicks } from './useCartClicks';

export { MAX_PER_CLICK };

export type AddToCartState =
  /** Nothing going on; also after a confirmed click. */
  | 'ready'
  /** The answer is not known yet. The product's buttons are off. */
  | 'sending'
  /** Retried in vain; the change may or may not have arrived. Offers `retry`,
   * with the product's buttons still off. */
  | 'unconfirmed'
  /** The unconfirmed click was overtaken by a later, confirmed one. */
  | 'check-quantity'
  /** Definitely not added. */
  | 'not-added';

const ADD_STATE: Record<ClickState, AddToCartState> = {
  sending: 'sending',
  unconfirmed: 'unconfirmed',
  'check-quantity': 'check-quantity',
  refused: 'not-added',
};

export interface AddToCart extends Pick<CartClicks, 'add' | 'retry'> {
  state: AddToCartState;
}

export function useAddToCart(productId: string): AddToCart {
  const { state, add, retry } = useCartClicks(productId);
  const queue = clickQueueOf(useQueryClient());
  // What the page said is not said again when the visitor comes back to it.
  useEffect(() => () => queue.forget(productId), [queue, productId]);
  return { state: state ? ADD_STATE[state] : 'ready', add, retry };
}
