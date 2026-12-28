// The visitor's own reset: same name, language and page, everything else new.
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { ErrorAction } from '../api/dispatch';
import { useResetMine } from '../api/hooks';
import { useQuestion } from '../layout/useQuestion';

/** Which text of `store.reset.failure` says what went wrong. */
function failureOf(action: ErrorAction | null) {
  switch (action?.kind) {
    case undefined:
    case 'clearParticipant': // the page is about to leave
      return null;
    case 'reread':
      return 'unconfirmed';
    case 'nothingChangedRetry':
      return 'nothingChanged';
    case 'unscopedAlarm':
      return 'unscoped';
    default:
      return 'failed';
  }
}

/** `visit` is the conversation on show. */
export function ResetSession({ visit }: { visit: string }) {
  const { t } = useTranslation();
  const reset = useResetMine();
  const [isAsking, setIsAsking] = useState(false);
  /** The conversation the visitor asked to end. */
  const [asked, setAsked] = useState<string>();
  const boxRef = useRef<HTMLDivElement>(null);
  const questionRef = useRef<HTMLParagraphElement>(null);
  const startRef = useRef<HTMLButtonElement>(null);

  const { action, isPending } = reset;
  const hasAnswer = asked !== undefined && !isPending;
  // A new conversation says that it worked, also when the answer is an error or missing.
  const isDone = hasAnswer && (reset.isSuccess || asked !== visit);
  const failure = hasAnswer && !isDone ? failureOf(action) : null;
  const isQuestion = isAsking && !isDone;
  const canAnswer = useQuestion(boxRef, isQuestion);
  const isOff = isPending || !canAnswer;

  // The button pressed is replaced each time.
  const wasQuestion = useRef(isQuestion);
  useEffect(() => {
    if (wasQuestion.current === isQuestion) return;
    wasQuestion.current = isQuestion;
    if (document.activeElement !== document.body) return;
    (isQuestion ? questionRef : startRef).current?.focus({ preventScroll: true });
  }, [isQuestion]);

  return (
    <section className="summary" aria-labelledby="reset-title">
      <h2 id="reset-title" className="h3">
        {t('store.reset.title')}
      </h2>
      <p className="body">{t('store.reset.body')}</p>
      {isQuestion ? (
        <div ref={boxRef} className="question">
          <p ref={questionRef} tabIndex={-1}>
            {t('store.reset.question')}
          </p>
          <div className="actions">
            <button
              type="button"
              className="btn btn--primary"
              aria-disabled={isOff}
              onClick={() => {
                if (isOff) return;
                setAsked(visit);
                reset.start(visit);
              }}
            >
              {t(isPending ? 'store.reset.confirming' : 'store.reset.confirm')}
            </button>
            <button
              type="button"
              className="btn btn--ghost"
              aria-disabled={isOff}
              onClick={() => {
                if (isOff) return;
                setIsAsking(false);
                setAsked(undefined);
              }}
            >
              {t('store.reset.cancel')}
            </button>
          </div>
        </div>
      ) : (
        <button
          ref={startRef}
          type="button"
          className="btn btn--ghost"
          onClick={() => {
            setAsked(undefined);
            setIsAsking(true);
          }}
        >
          {t('store.reset.cta')}
        </button>
      )}
      <div className="note" role="status">
        {isDone && <p className="note--ok">{t('store.reset.done')}</p>}
        {failure && (
          <p className="note--alert">
            {t(`store.reset.failure.${failure}`, {
              status: action?.kind === 'unhandled' ? action.status : '',
            })}
          </p>
        )}
      </div>
    </section>
  );
}
