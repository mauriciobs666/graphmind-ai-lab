// The buttons that change one product in the cart: "Add to cart" on its page,
// "+", "−" and "remove" in the cart.
import { useQueryClient } from '@tanstack/react-query';
import { useSyncExternalStore } from 'react';
import { useVisitor } from '../visitor/VisitorContext';
import { type ClickState, clickQueueOf } from './clickQueue';

/** The most pieces one click adds or removes (§3.3). */
export const MAX_PER_CLICK = 20;

export interface CartClicks {
  /** What the last click came to; `undefined` when there is nothing to say. While
   * it is `sending` or `unconfirmed`, further clicks on the product do nothing. */
  state: ClickState | undefined;
  /** Asks for a name first if the visitor has not given one. */
  add: (quantity: number) => void;
  /** Without `quantity`, removes the whole line. */
  remove: (quantity?: number) => void;
  /** Sends the unconfirmed click once more. Does nothing in any other state. */
  retry: () => void;
}

export function useCartClicks(productId: string): CartClicks {
  const queue = clickQueueOf(useQueryClient());
  const { asVisitor } = useVisitor();
  const state = useSyncExternalStore(queue.subscribe, () => queue.stateOf(productId));
  return {
    state,
    add: (quantity) => asVisitor((session) => queue.add(session, { productId, op: 'add', quantity })),
    remove: (quantity) =>
      asVisitor((session) => queue.add(session, { productId, op: 'remove', quantity })),
    retry: () => queue.retry(productId),
  };
}
