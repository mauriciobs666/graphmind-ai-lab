import { useShownState } from '../api/useShownState';

/** How many pieces of a product are in the visitor's cart, as the server last said. */
export function useQuantityInCart(productId: string): number {
  return (useShownState()?.cart.items ?? [])
    .filter((item) => item.productId === productId)
    .reduce((sum, { quantity }) => sum + quantity, 0);
}
