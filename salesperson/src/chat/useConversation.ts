// The visitor's conversation, read again every two seconds while the chat is open.
import { type QueryClient, useQuery, useQueryClient } from '@tanstack/react-query';
import { useEffect, useState } from 'react';
import { ApiError } from '../api/client';
import type { MessageRow, StateResponse } from '../api/endpoints';
import { useErrorEffects } from '../api/hooks';
import { POLL_INTERVAL_MS } from '../api/polling';
import { queryKeys } from '../api/queryKeys';
import { useShownState } from '../api/useShownState';
import { participantAuthHeader } from '../session/storage';
import type { ParticipantSession } from '../session/types';
import { type Conversation, hasFailed, readWithFailure, withMessages } from './conversation';

export interface ShownConversation {
  /** `undefined` until it has been read. */
  conversation: Conversation | undefined;
  /** The last try to read it failed. It is tried again. */
  isCutOff: boolean;
  /** No turn is going on, and the messages were read after the last one: whatever the
   * visitor may be answering is on the page. Not "the agent spoke last": a turn can end
   * without an answer. */
  isUpToDate: boolean;
  /** A turn is going on, or was, and its answer may be missing on the page. Not merely "not
   * read since": a new visitor's chat has had no turn. */
  isAnswerDue: boolean;
}

/** One count for the whole page: what a chat has read stays when it is drawn anew, and must
 * not look as if it was read in the new one's pause. */
let pauses = 0;
const nextPause = () => (pauses += 1);

export function useConversation(session: ParticipantSession, isOpen: boolean): ShownConversation {
  const { participantId } = session;
  const queryClient = useQueryClient();
  const dispatch = useErrorEffects();
  const queryKey = queryKeys.messages(participantId);
  const stateKey = queryKeys.state(participantId);
  const state = useShownState();
  const isTurnOver = state?.turn.state === 'idle';
  // Each turn that is seen ends a pause, while drawing: no "Send" may lie in between.
  const [pause, setPause] = useState(nextPause);
  const [wasTurnOver, setWasTurnOver] = useState(isTurnOver);
  if (wasTurnOver !== isTurnOver) {
    setWasTurnOver(isTurnOver);
    if (!isTurnOver) setPause(nextPause());
  }
  const [hasSeenTurn, setHasSeenTurn] = useState(false);
  if (state && !isTurnOver && !hasSeenTurn) setHasSeenTurn(true);

  const { data, error, dataUpdatedAt, errorUpdatedAt } = useQuery<Conversation>({
    queryKey,
    queryFn: async ({ signal }) => ({
      ...(await readWithFailure(
        participantAuthHeader(session),
        queryClient.getQueryData(queryKey),
        queryClient.getQueryData(stateKey),
        signal,
      )),
      readInPause: isTurnOver ? pause : undefined,
    }),
    enabled: isOpen,
    refetchInterval: POLL_INTERVAL_MS,
    retry: 0, // the next poll is the retry
    networkMode: 'always', // the shop may run on this very computer
  });

  useEffect(() => {
    if (error instanceof ApiError) dispatch('messagesRead', error, 'poll');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [error]);

  const visit = state?.visit ?? null;
  const isUpToDate = isTurnOver && data?.readInPause === pause;
  // Another conversation, or a turn that has just ended: read now, not at the next poll.
  useEffect(() => {
    void queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
  }, [queryClient, participantId, visit, isTurnOver]);
  // While the first reading is on its way, TanStack Query begins no other. If that one was
  // sent before /state had said that no turn is going on, read again as soon as it is here.
  const isFirstHere = data !== undefined;
  useEffect(() => {
    if (isFirstHere && isTurnOver && !isUpToDate) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isFirstHere]);

  const newestId = data?.rows.at(-1)?.msgId;
  // A new message often ends the turn.
  useEffect(() => {
    if (newestId) {
      void queryClient.invalidateQueries({ queryKey: queryKeys.state(participantId) });
    }
  }, [queryClient, participantId, newestId]);

  // Read at once, not at the next poll: only then is there a word about the failed turn.
  const isUncertain = hasFailed(state) && newestId !== undefined && newestId !== data?.failedAt;
  useEffect(() => {
    if (isUncertain) void queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
  }, [queryClient, participantId, newestId, isUncertain]);

  // After a reset in another tab the old conversation is not shown until the new one is here.
  const isOver = data !== undefined && data.visit !== null && visit !== null && data.visit !== visit;
  return {
    conversation: isOver ? undefined : data,
    isCutOff: errorUpdatedAt > dataUpdatedAt,
    isUpToDate: isUpToDate && !isOver,
    isAnswerDue: hasSeenTurn && !isUpToDate,
  };
}

/** What /state will say when a turn has begun. */
export const TURN_BEGUN: Pick<StateResponse, 'turn'> = {
  turn: { state: 'thinking', queuePosition: 0, lastTurn: null },
};

/** The shop has said that a turn has begun, but not how it goes: until /state is read
 * again, the page waits for its answer. */
export function showTurnBegun(queryClient: QueryClient, participantId: string): void {
  queryClient.setQueryData<StateResponse>(
    queryKeys.state(participantId),
    (old) => old && { ...old, ...TURN_BEGUN },
  );
}

/** Shows a message that the server has just answered with, before the next poll. Whoever
 * posts one (the visitor's text, a checkout) calls this with the answer.
 * `changes` is what /state will say because of it. */
export async function showMessage(
  queryClient: QueryClient,
  participantId: string,
  row: MessageRow,
  changes: Partial<StateResponse> = {},
): Promise<void> {
  const queryKey = queryKeys.messages(participantId);
  const stateKey = queryKeys.state(participantId);
  // A poll sent before the message was posted would take it away again. The read below
  // ends an older one of `/state` too, but of the messages only while the chat is open.
  await queryClient.cancelQueries({ queryKey });
  queryClient.setQueryData<Conversation>(
    queryKey,
    (old) => old && { ...old, rows: withMessages(old.rows, [row]) },
  );
  queryClient.setQueryData<StateResponse>(stateKey, (old) => old && { ...old, ...changes });
  void queryClient.invalidateQueries({ queryKey });
  void queryClient.invalidateQueries({ queryKey: stateKey });
}
