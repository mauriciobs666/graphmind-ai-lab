// Sending the visitor's message. The server cannot tell a repeated message from a
// second one, and a "yes" places an order. So a message is sent once, and when the
// answer does not come, the conversation itself says whether it arrived. Until that is
// known, nothing else can be sent and nothing is said to be sent.
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef, useState } from 'react';
import { ApiError } from '../api/client';
import { type MessageRow, type StateResponse, getState, postMessage } from '../api/endpoints';
import { useErrorEffects } from '../api/hooks';
import { POLL_INTERVAL_MS } from '../api/polling';
import { queryKeys } from '../api/queryKeys';
import { useShownState } from '../api/useShownState';
import { participantAuthHeader } from '../session/storage';
import type { ParticipantSession } from '../session/types';
import { type Conversation, readConversation } from './conversation';
import { type Unsent, loadUnsent, saveUnsent } from './unsent';
import { TURN_BEGUN, showMessage, showTurnBegun } from './useConversation';

/** What became of a message. */
export type SendOutcome =
  | 'sent'
  /** It is in the conversation, but no answer to it will come. */
  | 'unanswered'
  /** Not in the conversation. */
  | 'lost'
  /** Not taken: the agent was still answering, for example in another tab. */
  | 'busy'
  /** Not taken: a reset has ended the conversation it was written in. */
  | 'visit-reset'
  /** Not taken as it is. */
  | 'refused'
  /** The visitor's session is over. */
  | 'ended';

const ARRIVED: readonly SendOutcome[] = ['sent', 'unanswered'];

/** While a message is on its way. */
export type SendProgress =
  | 'sending'
  /** No usable answer: reading whether it arrived. */
  | 'checking'
  /** That cannot be read either; tried again. */
  | 'unreachable';

const isOwn = ({ role }: MessageRow) => role !== 'assistant';

/** Where the message is in the conversation, or -1. The same text among `knownIds`, the
 * messages shown before it was sent, is an earlier message. */
const indexOfSent = (rows: readonly MessageRow[], text: string, knownIds: ReadonlySet<string>) =>
  rows.findIndex((row) => isOwn(row) && row.text === text && !knownIds.has(row.msgId));

/** Whether a message without an answer has arrived; `undefined` while the shop is still at work on it. */
export function reconcilePostMessageFailure(
  text: string,
  knownIds: ReadonlySet<string>,
  rows: readonly MessageRow[],
  state: StateResponse,
): 'sent' | 'unanswered' | 'lost' | undefined {
  const isBusy = state.turn.state !== 'idle';
  const at = indexOfSent(rows, text, knownIds);
  if (at < 0) return isBusy ? undefined : 'lost';
  return isBusy || rows.slice(at).some((row) => !isOwn(row)) ? 'sent' : 'unanswered';
}

export interface SendMessage {
  /** `undefined` when no message is on its way. */
  progress: SendProgress | undefined;
  /** Of the last message; `undefined` before it and while one is on its way. */
  outcome: SendOutcome | undefined;
  /** `shown` is the conversation the visitor sees while sending. */
  send: (text: string, shown: Conversation) => void;
  /** Takes back what was said about the last message. */
  forget: () => void;
}

interface Sending {
  text: string;
  shown: Conversation;
  knownIds: ReadonlySet<string>;
  /** Sent before a reload of the page: only its fate is to be found out. */
  isFromBefore?: boolean;
}

/** `conversation` is the one that is shown, `onArrived` empties the field. */
export function useSendMessage(
  session: ParticipantSession,
  conversation: Conversation | undefined,
  onArrived: () => void,
): SendMessage {
  const { participantId } = session;
  const auth = participantAuthHeader(session);
  const queryClient = useQueryClient();
  const dispatch = useErrorEffects();
  const [progress, setProgress] = useState<SendProgress>('sending');
  /** Set in the event itself: `isPending` is only known after the next drawing. */
  const isUnderWay = useRef(false);
  const leaving = useRef<AbortController>(null);
  useEffect(() => {
    const controller = new AbortController();
    leaving.current = controller;
    return () => controller.abort();
  }, []);

  const pause = () =>
    new Promise<void>((resolve, reject) => {
      const { signal } = leaving.current!;
      const timer = setTimeout(resolve, POLL_INTERVAL_MS);
      signal.addEventListener('abort', () => {
        clearTimeout(timer);
        reject(signal.reason);
      });
    });

  /** Believes only what two readings in a row say: the first may have overtaken the
   * message on its way to the shop. */
  async function findOut({ text, shown, knownIds }: Sending): Promise<SendOutcome> {
    let before: SendOutcome | undefined;
    for (;;) {
      const { signal } = leaving.current!;
      try {
        // First the turn, then the messages: the answer of a turn that is over is there.
        const state = await getState(auth, { signal });
        const { rows } = await readConversation(auth, shown, state, signal);
        setProgress('checking');
        if (shown.visit !== null && state.visit !== shown.visit) return 'visit-reset';
        const now = reconcilePostMessageFailure(text, knownIds, rows, state);
        if (now === 'sent' || (now && now === before)) return now;
        before = now;
      } catch (error) {
        if (signal.aborted) throw error;
        if (error instanceof ApiError && dispatch('state', error, 'user').kind === 'clearParticipant') {
          return 'ended';
        }
        setProgress('unreachable');
      }
      await pause();
    }
  }

  const mutation = useMutation({
    retry: 0, // never sent twice
    networkMode: 'always', // offline, it fails and says so instead of waiting in silence
    mutationFn: async (sending: Sending): Promise<SendOutcome> => {
      if (sending.isFromBefore) {
        setProgress('checking');
        return findOut(sending);
      }
      setProgress('sending');
      try {
        const row = await postMessage(auth, sending.text);
        await showMessage(queryClient, participantId, row, {
          ...TURN_BEGUN,
          languageLocked: true,
        });
        return 'sent';
      } catch (error) {
        if (error instanceof ApiError) {
          const action = dispatch('messagesPost', error, 'user');
          if (action.kind === 'clearParticipant') return 'ended';
          if (action.kind === 'turnInProgressRetain') return 'busy';
          if (action.kind === 'visitReset') return 'visit-reset';
          if (action.kind === 'fieldError') return 'refused';
          if (action.kind === 'nothingChangedRetry') return 'lost';
          if (action.kind === 'deadTurn') return 'unanswered';
        }
        setProgress('checking');
        return findOut(sending);
      }
    },
    onSettled: () => {
      isUnderWay.current = false;
    },
    onSuccess: (outcome) => {
      if (loadUnsent(participantId)) saveUnsent(null);
      // Its answer, or the one that was in the way, may already be there and not on the page.
      if (outcome === 'sent' || outcome === 'busy') showTurnBegun(queryClient, participantId);
      if (ARRIVED.includes(outcome)) onArrived();
      if (outcome === 'ended') return;
      void queryClient.invalidateQueries({ queryKey: queryKeys.messages(participantId) });
      void queryClient.invalidateQueries({ queryKey: queryKeys.state(participantId) });
    },
  });

  function start(sending: Sending) {
    // Both: just after the end, the page still shows the text that has gone.
    if (isUnderWay.current || mutation.isPending) return;
    isUnderWay.current = true;
    const { text, shown, knownIds, isFromBefore } = sending;
    if (!isFromBefore) {
      saveUnsent({ participantId, text, visit: shown.visit, knownIds: [...knownIds] });
    }
    mutation.mutate(sending);
  }

  useEffect(() => {
    const unsent: Unsent | null = loadUnsent(participantId);
    if (!unsent) return;
    const { text, visit, knownIds } = unsent;
    const shown = { rows: [], visit, isSettled: false }; // read whole
    start({ text, shown, knownIds: new Set(knownIds), isFromBefore: true });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // It was slower than the check that called it lost.
  const sent = mutation.data === 'lost' ? mutation.variables : undefined;
  const hasArrivedLate =
    sent !== undefined &&
    conversation !== undefined &&
    (sent.shown.visit === null || conversation.visit === sent.shown.visit) &&
    indexOfSent(conversation.rows, sent.text, sent.knownIds) >= 0;
  useEffect(() => {
    if (!hasArrivedLate) return;
    onArrived();
    mutation.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasArrivedLate]);

  // What became of a message says nothing about the conversation after a reset, unless
  // the reset is what became of it.
  const visit = useShownState()?.visit;
  const sentIn = mutation.variables?.shown.visit;
  const isOver =
    mutation.data !== 'visit-reset' && Boolean(sentIn) && visit !== undefined && visit !== sentIn;

  // Said only while that message is the last one: another tab may have written since.
  const last = conversation?.rows.at(-1);
  const isLast =
    mutation.variables !== undefined &&
    last !== undefined &&
    isOwn(last) &&
    last.text === mutation.variables.text &&
    !mutation.variables.knownIds.has(last.msgId);
  const outcome = mutation.data === 'unanswered' && !isLast ? 'sent' : mutation.data;

  return {
    progress: mutation.isPending ? progress : undefined,
    outcome: isOver ? undefined : outcome,
    send: (text, shown) => {
      start({ text, shown, knownIds: new Set(shown.rows.map(({ msgId }) => msgId)) });
    },
    forget: () => {
      if (!isUnderWay.current) mutation.reset();
    },
  };
}
