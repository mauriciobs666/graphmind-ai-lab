// The conversation with the shop's agent, inside the dock. It stays mounted while the
// dock is closed, so a half-written message and the place in the conversation are kept.
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { useShownState } from '../api/useShownState';
import type { ParticipantSession } from '../session/types';
import { SHOP_NAME } from '../shop';
import { ChatStatus } from './ChatStatus';
import { Composer } from './Composer';
import { Transcript } from './Transcript';
import { useConversation } from './useConversation';
import { useSendMessage } from './useSendMessage';

export interface ChatProps {
  session: ParticipantSession;
  isOpen: boolean;
}

/** Give it the visitor's id as `key`: another visitor has another chat. */
export function Chat({ session, isOpen }: ChatProps) {
  const { t } = useTranslation();
  const { conversation, isCutOff } = useConversation(session, isOpen);
  const turn = useShownState()?.turn;
  const [text, setText] = useState('');
  const { progress, outcome, send, forget } = useSendMessage(
    session,
    useCallback(() => setText(''), []),
  );

  const rows = conversation?.rows;
  const isSending = progress !== undefined;
  const isAgentBusy = turn !== undefined && turn.state !== 'idle';
  const message = text.trim();
  const canSend = conversation !== undefined && !isSending && !isAgentBusy && message !== '';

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
        outcome={outcome}
        isCutOff={isCutOff}
        isUnanswered={rows?.at(-1)?.role === 'user'}
        text={text}
      />
      <Composer
        text={text}
        onChange={(next) => {
          forget();
          setText(next);
        }}
        onSend={() => conversation && send(message, conversation)}
        isSending={isSending}
        canSend={canSend}
      />
    </div>
  );
}
