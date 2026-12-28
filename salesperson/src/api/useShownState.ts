// The visitor's state as the server last gave it. Listens to the `/state` that
// `StoreLayout` polls; `useShopState` would start a second poll beside it.
import { useQuery } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { useSession } from '../session/SessionContext';
import { participantAuthHeader } from '../session/storage';
import { type StateResponse, getState } from './endpoints';
import { POLL_INTERVAL_MS } from './polling';
import { queryKeys } from './queryKeys';

/** A reading that takes longer leaves the last one older than three polls. */
const SLOW_AFTER_POLLS = 2;

export interface Shown {
  /** `undefined` without a name, and until it has been read. */
  state: StateResponse | undefined;
  /** The last try to read it failed, or the shop does not answer. It is tried again. */
  isCutOff: boolean;
}

function useLastReading() {
  const { participant } = useSession();
  return useQuery<StateResponse>({
    queryKey: queryKeys.state(participant?.participantId),
    // Never asks by itself; TanStack Query complains in the console without it.
    queryFn: ({ signal }) => getState(participantAuthHeader(participant!), { signal }),
    enabled: false,
    // A reading that an invalidation starts has the settings of whoever was drawn last. The
    // next poll is its retry; one of its own would keep the poll waiting.
    retry: 0,
  });
}

export function useShown(): Shown {
  const { data, dataUpdatedAt, errorUpdatedAt, isFetching } = useLastReading();
  // Not the age of the last reading: in a background tab nobody reads, and nothing is wrong.
  const [isSlow, setIsSlow] = useState(false);
  useEffect(() => {
    if (!isFetching) return;
    const timer = setTimeout(() => setIsSlow(true), SLOW_AFTER_POLLS * POLL_INTERVAL_MS);
    return () => {
      clearTimeout(timer);
      setIsSlow(false);
    };
  }, [isFetching, dataUpdatedAt]);
  return {
    state: data,
    isCutOff: errorUpdatedAt > dataUpdatedAt || (data !== undefined && isSlow),
  };
}

export function useShownState(): StateResponse | undefined {
  return useLastReading().data;
}
