// The visitor's state as the server last gave it. Listens to the `/state` that
// `StoreLayout` polls; `useShopState` would start a second poll beside it.
import { useQuery } from '@tanstack/react-query';
import { useSession } from '../session/SessionContext';
import { participantAuthHeader } from '../session/storage';
import { type StateResponse, getState } from './endpoints';
import { queryKeys } from './queryKeys';

export interface Shown {
  /** `undefined` without a name, and until it has been read. */
  state: StateResponse | undefined;
  /** The last try to read it failed. It is tried again. */
  isCutOff: boolean;
}

export function useShown(): Shown {
  const { participant } = useSession();
  const { data, dataUpdatedAt, errorUpdatedAt } = useQuery<StateResponse>({
    queryKey: queryKeys.state(participant?.participantId),
    // Never asks by itself; TanStack Query complains in the console without it.
    queryFn: ({ signal }) => getState(participantAuthHeader(participant!), { signal }),
    enabled: false,
  });
  return { state: data, isCutOff: errorUpdatedAt > dataUpdatedAt };
}

export function useShownState(): StateResponse | undefined {
  return useShown().state;
}
