// What is going on in the chat besides the messages, in one place above the text
// field, so that a screen reader reads each of them once.
import { useTranslation } from 'react-i18next';
import type { TurnBlock } from '../api/endpoints';
import { CheckoutNote } from '../checkout/CheckoutNote';
import { MAX_MESSAGE_LENGTH } from './Composer';
import type { SendOutcome, SendProgress } from './useSendMessage';

export interface ChatStatusProps {
  turn: TurnBlock | undefined;
  progress: SendProgress | undefined;
  outcome: SendOutcome | undefined;
  /** The conversation cannot be read at the moment. */
  isCutOff: boolean;
  /** The last message is the visitor's. */
  isUnanswered: boolean;
  /** What is in the text field. */
  text: string;
}

/** Outcomes after which the text is still in the field. */
const NOT_SENT: readonly (SendOutcome | undefined)[] = ['lost', 'busy', 'visit-reset', 'refused'];

export function ChatStatus({ turn, progress, outcome, isCutOff, isUnanswered, text }: ChatStatusProps) {
  const { t } = useTranslation();
  const isNotSent = !progress && NOT_SENT.includes(outcome);
  // Not beside "was not sent": which message is meant would not be clear.
  const hasNoAnswer =
    !progress &&
    !isNotSent &&
    turn?.state === 'idle' &&
    (turn.lastTurn === 'failed' || (outcome === 'unanswered' && isUnanswered));

  return (
    <div className="chat__status" role="status">
      {progress && (
        <p className={progress === 'unreachable' ? 'chat__note' : undefined}>
          {t(`store.chat.progress.${progress}`)}
        </p>
      )}
      {!progress && isCutOff && <p className="chat__note">{t('store.chat.cutOff')}</p>}
      {!progress && turn?.state === 'thinking' && (
        <p className="chat__busy">
          {t('store.chat.thinking')}
          <span className="dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
        </p>
      )}
      {!progress && turn?.state === 'queued' && (
        <p className="chat__busy">
          {/* 0 is a place too: the next one. */}
          {turn.queuePosition === 0
            ? t('store.chat.next')
            : t('store.chat.ahead', { count: turn.queuePosition })}
        </p>
      )}
      <CheckoutNote className="chat__note" />
      {isNotSent && <p className="chat__note">{t(`store.chat.notSent.${outcome}`)}</p>}
      {hasNoAnswer && <p className="chat__note">{t('store.chat.noAnswer')}</p>}
      {text.length >= MAX_MESSAGE_LENGTH && (
        <p>{t('store.chat.full', { max: MAX_MESSAGE_LENGTH })}</p>
      )}
    </div>
  );
}
