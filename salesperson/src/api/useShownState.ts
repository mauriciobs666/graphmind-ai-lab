// The visitor's state as the server last gave it. Listens to the `/state` that
// `StoreLayout` polls; `useShopState` would start a second poll beside it.
import { useQuery } from '@tanstack/react-query';
import { useSession } from '../session/SessionContext';
import { participantAuthHeader } from '../session/storage';
import { type StateResponse, getState } from './endpoints';
import { queryKeys } from './queryKeys';

export function useShownState(): StateResponse | undefined {
  const { participant } = useSession();
  return useQuery<StateResponse>({
    queryKey: queryKeys.state(participant?.participantId),
    // Never asks by itself; TanStack Query complains in the console without it.
    queryFn: ({ signal }) => getState(participantAuthHeader(participant!), { signal }),
    enabled: false,
  }).data;
}
