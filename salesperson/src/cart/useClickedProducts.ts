import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useSyncExternalStore } from 'react';
import { clickQueueOf } from './clickQueue';

/** The products whose last click has a state, for a page that says what came of each.
 * What the visitor has read there is forgotten when they leave it. */
export function useClickedProducts(): string[] {
  const queue = clickQueueOf(useQueryClient());
  useEffect(() => () => queue.productIds().forEach((id) => queue.forget(id)), [queue]);
  const ids = useSyncExternalStore(queue.subscribe, () => queue.productIds().join('\n'));
  return ids ? ids.split('\n') : [];
}
