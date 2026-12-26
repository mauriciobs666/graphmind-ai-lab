// How many pieces of a product are in the visitor's cart, as the server last
// said. Listens to the `/state` that `StoreLayout` polls; `useShopState` would
// start a second poll beside it.
import { useQuery } from '@tanstack/react-query';
import type { StateResponse } from '../api/endpoints';
import { queryKeys } from '../api/hooks';
import { useSession } from '../session/SessionContext';

export function useQuantityInCart(productId: string): number {
  const { participant } = useSession();
  const { data } = useQuery<StateResponse>({
    queryKey: queryKeys.state(participant?.participantId),
    enabled: false,
  });
  return (data?.cart.items ?? [])
    .filter((item) => item.productId === productId)
    .reduce((sum, { quantity }) => sum + quantity, 0);
}
