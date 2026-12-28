// "Cancel order", and the question before it. The question is about one order: it goes
// away with that order, and is never answered for another one.
import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { OrderBlock } from '../api/endpoints';
import { formatPrice } from '../i18n/format';
import { useQuestion } from '../layout/useQuestion';

interface CancelOrderProps {
  /** One that can be cancelled. */
  order: OrderBlock;
  /** A change of it is on its way, so another cannot start… */
  isPending: boolean;
  /** …and it is this one, which cannot be taken back. */
  isCancelling: boolean;
  /** The question opens. */
  onAsk: () => void;
  onConfirm: () => void;
  /** The question went away, and the focus with it, because there is another order. */
  onFocusLost: () => void;
}

export function CancelOrder({
  order,
  isPending,
  isCancelling,
  onAsk,
  onConfirm,
  onFocusLost,
}: CancelOrderProps) {
  const { t } = useTranslation();
  /** The order the visitor is asked about. */
  const [asked, setAsked] = useState<string>();
  const boxRef = useRef<HTMLDivElement>(null);
  const questionRef = useRef<HTMLParagraphElement>(null);
  const startRef = useRef<HTMLButtonElement>(null);
  const isQuestion = asked === order.orderId;
  const canAnswer = useQuestion(boxRef, isQuestion);

  // The button pressed is replaced each time.
  const wasQuestion = useRef(isQuestion);
  useEffect(() => {
    if (wasQuestion.current === isQuestion) return;
    wasQuestion.current = isQuestion;
    if (document.activeElement !== document.body) return;
    if (isQuestion) questionRef.current?.focus({ preventScroll: true });
    else if (asked === undefined) startRef.current?.focus({ preventScroll: true });
    else onFocusLost();
  }, [isQuestion, asked, onFocusLost]);

  if (!isQuestion) {
    return (
      <button
        ref={startRef}
        type="button"
        className="btn btn--ghost btn--block"
        aria-disabled={isPending}
        onClick={() => {
          if (isPending) return;
          setAsked(order.orderId);
          onAsk();
        }}
      >
        {t('store.order.cancel.cta')}
      </button>
    );
  }

  const keep = () => !isCancelling && setAsked(undefined);
  return (
    <div ref={boxRef} className="question" onKeyDown={({ key }) => key === 'Escape' && keep()}>
      <p ref={questionRef} tabIndex={-1}>
        {t('store.order.cancel.question', {
          number: order.orderId,
          total: formatPrice(order.total),
        })}
      </p>
      <div className="actions">
        <button
          type="button"
          className="btn btn--primary"
          aria-disabled={isCancelling || !canAnswer}
          onClick={() => canAnswer && keep()}
        >
          {t('store.order.cancel.keep')}
        </button>
        <button
          type="button"
          className="btn btn--ghost"
          aria-disabled={isPending || !canAnswer}
          onClick={() => canAnswer && onConfirm()}
        >
          {t(`store.order.cancel.${isCancelling ? 'confirming' : 'confirm'}`)}
        </button>
      </div>
    </div>
  );
}
