// The product page's "Add to cart", seen from the page. The page draws `state`
// and calls `add` and `retry`; it knows nothing about names, requests or
// repeats. The real implementation (docs/plans/cyber-storefront.md §3.2, §3.4)
// replaces the body of `useAddToCart`; this one sends nothing and says so.
//
// How many pieces are in the cart is not part of this: the page reads that from
// `/state`, so it only ever reports what the server has confirmed.
import { useState } from 'react';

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

export interface AddToCart {
  state: AddToCartState;
  /** Adds `quantity` (1 to `MAX_PER_CLICK`) pieces, asking for a name first if
   * the visitor has not given one. */
  add: (quantity: number) => void;
  /** Sends the unconfirmed change once more. Called in `unconfirmed` only. */
  retry: () => void;
}

/** The most pieces one `POST /cart` accepts (§3.3). */
export const MAX_PER_CLICK = 20;

export function useAddToCart(_productId: string): AddToCart {
  const [state, setState] = useState<AddToCartState>('ready');
  return { state, add: () => setState('not-added'), retry: () => {} };
}
