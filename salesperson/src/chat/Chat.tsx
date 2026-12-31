// The conversation with the shop's agent, inside the dock. It stays mounted while the
// dock is closed, so a half-written message and the place in the conversation are kept.
import { useQueryClient } from '@tanstack/react-query';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { wasResetHere } from '../api/hooks';
import { useShownState } from '../api/useShownState';
import { useCheckout } from '../checkout/useCheckout';
import type { ParticipantSession } from '../session/types';
import { SHOP_NAME } from '../shop';
import { ChatStatus } from './ChatStatus';
import { Composer } from './Composer';
import { Transcript } from './Transcript';
import { useConversation } from './useConversation';
import { useIsSlow } from './useIsSlow';
import { loadUnsent } from './unsent';
import { useSendMessage } from './useSendMessage';

export interface ChatProps {
  session: ParticipantSession;
  isOpen: boolean;
}

/** Give it the visitor's id as `key`: another visitor has another chat. */
export function Chat({ session, isOpen }: ChatProps) {
  const { t } = useTranslation();
  const { conversation, isCutOff, isUpToDate, isAnswerDue } = useConversation(session, isOpen);
  const { turn, visit } = useShownState() ?? {};
  // A reload may have come before it was known what became of the last message.
  const [text, setText] = useState(() => loadUnsent(session.participantId)?.text ?? '');
  /** Why the text in the field was not sent when the visitor wanted to send it. It is not
   * sent later by itself: the shop may say something first, and a "yes" to words that the
   * visitor has not seen would order. */
  const [held, setHeld] = useState<'busy' | 'early'>();
  const { progress, outcome, send, forget } = useSendMessage(
    session,
    conversation,
    useCallback(() => {
      setHeld(undefined);
      setText('');
    }, []),
  );
  const checkout = useCheckout();

  const rows = conversation?.rows;
  const newest = rows?.at(-1);
  const isSending = progress !== undefined;
  const message = text.trim();
  const ownId = rows?.findLast(({ role }) => role !== 'assistant')?.msgId;
  const isSlow = useIsSlow(turn?.state, ownId);

  // The visitor's own reset clears the chat, and this belongs to it. After a reset in
  // another tab it stays, and also while the fate of a message is still open.
  const queryClient = useQueryClient();
  const lastVisit = useRef(visit);
  useEffect(() => {
    const ended = lastVisit.current;
    if (visit === undefined || visit === ended) return;
    lastVisit.current = visit;
    if (ended === undefined || isSending || !wasResetHere(queryClient, ended)) return;
    forget();
    setHeld(undefined);
    setText('');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visit]);

  const canSend =
    conversation !== undefined &&
    !isSending &&
    isUpToDate &&
    !checkout.isRunning &&
    message !== '';

  function handleSend() {
    if (canSend) {
      setHeld(undefined);
      send(message, conversation);
    } else if (message !== '' && !isSending) {
      // An answer that is not on the page yet is still being given.
      setHeld(conversation && isAnswerDue ? 'busy' : 'early');
    }
  }

  return (
    <div className="chat">
      {rows ? (
        <Transcript
          rows={rows}
          // The shop greets, unless it has already spoken first (at the checkout).
          greeting={
            rows[0]?.role === 'assistant'
              ? null
              : t('store.chat.greeting', { shop: SHOP_NAME, name: session.displayName })
          }
          isOpen={isOpen}
        />
      ) : (
        <p className="chat__middle chat__loading">{!isCutOff && t('store.chat.loading')}</p>
      )}
      <ChatStatus
        turn={turn}
        progress={progress}
        outcome={held ?? outcome}
        isCutOff={isCutOff}
        isSlow={isSlow}
        failedAt={isUpToDate && newest && newest.msgId === conversation?.failedAt ? newest : undefined}
        text={text}
      />
      <Composer
        text={text}
        onChange={(next) => {
          forget();
          checkout.forget();
          setHeld(undefined);
          setText(next);
        }}
        onSend={handleSend}
        isSending={isSending}
        canSend={canSend}
      />
    </div>
  );
}
