// What is going on in the chat besides the messages, in one place above the text
// field, so that a screen reader reads each of them once.
import { useTranslation } from 'react-i18next';
import type { MessageRow, TurnBlock } from '../api/endpoints';
import { CheckoutNote } from '../checkout/CheckoutNote';
import { MAX_MESSAGE_LENGTH } from './Composer';
import { shopReport } from './shopFacts';
import type { SendOutcome, SendProgress } from './useSendMessage';

export interface ChatStatusProps {
  turn: TurnBlock | undefined;
  progress: SendProgress | undefined;
  /** `early`: not sent, because the chat was not ready. */
  outcome: SendOutcome | 'early' | undefined;
  /** The conversation cannot be read at the moment. */
  isCutOff: boolean;
  /** The agent has been at it for longer than usual. */
  isSlow: boolean;
  /** The last message, if the turn it belongs to has failed. */
  failedAt: MessageRow | undefined;
  /** What is in the text field. */
  text: string;
}

/** Outcomes after which the text is still in the field. */
const NOT_SENT: readonly ChatStatusProps['outcome'][] = ['lost', 'busy', 'early', 'visit-reset', 'refused'];

/** What there is to say about a turn that failed after `newest`. `undefined` when an answer
 * of the agent stands there. */
function endOf(newest: MessageRow) {
  // Also true when an address was saved: `/messages` has no word about that.
  return newest.role === 'assistant' ? shopReport(newest.text) : 'noAnswer';
}

export function ChatStatus({ turn, progress, outcome, isCutOff, isSlow, failedAt, text }: ChatStatusProps) {
  const { t } = useTranslation();
  const hasFailed = turn?.state === 'idle' && turn.lastTurn === 'failed' && failedAt !== undefined;
  // "Send it after the answer" is over when none will come: then the end is what counts.
  const isNotSent = !progress && NOT_SENT.includes(outcome) && !(outcome === 'busy' && hasFailed);
  // Not beside "was not sent": which message is meant would not be clear.
  const isTurnOver = !progress && !isNotSent && turn?.state === 'idle';
  let end: ReturnType<typeof endOf>;
  if (isTurnOver && outcome === 'unanswered') end = 'noAnswer';
  else if (isTurnOver && hasFailed) end = endOf(failedAt);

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
      {!progress && !isCutOff && isSlow && <p>{t('store.chat.slow')}</p>}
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
      {end && <p className="chat__note">{t(`store.chat.end.${end}`)}</p>}
      {text.length >= MAX_MESSAGE_LENGTH && (
        <p>{t('store.chat.full', { max: MAX_MESSAGE_LENGTH })}</p>
      )}
    </div>
  );
}
