import { useCallback, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { useCatalogue } from '../api/catalogue';
import type { ErrorAction } from '../api/dispatch';
import type { OrderBlock, OrderChange, OrderStatus, OrderTransition } from '../api/endpoints';
import { useAdvanceOrder } from '../api/hooks';
import { PurchaseLine } from '../components/purchase/PurchaseLine';
import { Totals } from '../components/purchase/Totals';
import { formatDate } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';
import { CancelOrder } from './CancelOrder';
import { EmptyPage } from './EmptyPage';
import { VisitorPage } from './VisitorPage';

export function OrderPage() {
  const { t } = useTranslation();
  const headingRef = useRef<HTMLHeadingElement>(null);
  const toHeading = useCallback(() => headingRef.current?.focus({ preventScroll: true }), []);
  const empty = (
    <EmptyPage title={t('store.order.emptyTitle')} body={t('store.order.emptyBody')} />
  );
  return (
    <VisitorPage
      heading={t('store.page.order')}
      crumb={t('store.order.crumb')}
      headingRef={headingRef}
      empty={empty}
    >
      {({ order }) => (order ? <PlacedOrder order={order} onButtonGone={toHeading} /> : empty)}
    </VisitorPage>
  );
}

const CHANGES = {
  fulfill: { from: 'placed', to: 'fulfilled' },
  deliver: { from: 'fulfilled', to: 'delivered' },
  cancel: { from: 'placed', to: 'cancelled' },
} as const satisfies Record<OrderTransition, { from: OrderStatus; to: OrderStatus }>;

/** Which text of `store.order.failure` says what went wrong, if anything did: whatever
 * the answer was, `order` is read after it, and may be a newer one than the one `asked` for. */
function failureOf(
  action: ErrorAction | null,
  asked: OrderChange | undefined,
  { orderId, status }: OrderBlock,
) {
  if (action?.kind === 'orderNotCurrent') return 'newer';
  if (asked?.orderId !== orderId) return null;
  const { from, to } = CHANGES[asked.transition];
  if (status === to) return null;
  switch (action?.kind) {
    case undefined:
    case 'clearParticipant': // the page is about to leave
      return null;
    case 'staleOrderRefresh':
      return 'stale';
    case 'reread':
      return 'unconfirmed';
    default:
      return status === from ? 'failed' : null;
  }
}

interface PlacedOrderProps {
  order: OrderBlock;
  onButtonGone: () => void;
}

function PlacedOrder({ order, onButtonGone }: PlacedOrderProps) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const products = useCatalogue(locale).data?.products;
  const { advance, action, forgetAction, isPending, variables } = useAdvanceOrder();
  const { orderId, status } = order;
  const failure = isPending ? null : failureOf(action, variables, order);

  // "Cancel order" goes away with the status it belongs to.
  useEffect(() => {
    if (status !== 'placed' && document.activeElement === document.body) onButtonGone();
  }, [status, onButtonGone]);

  const step = (transition: 'fulfill' | 'deliver', isPossible: boolean) => {
    const isOff = !isPossible || isPending;
    return (
      <button
        type="button"
        className="btn btn--ghost"
        aria-disabled={isOff}
        onClick={() => !isOff && advance({ orderId, transition })}
      >
        {t(`store.order.demo.${transition}`)}
      </button>
    );
  };

  return (
    <div className="cart cart--order">
      <ul className="lines" role="list" aria-label={t('store.order.lines')}>
        {order.lines.map((line) => (
          <PurchaseLine
            key={line.productId}
            line={line}
            unitPrice={line.unitPrice}
            product={products?.find((product) => product.productId === line.productId)}
            quantity={
              <p className="line__count">
                <span className="sr-only">{t('store.product.quantity')}: </span>
                <span aria-hidden="true">× </span>
                {line.quantity}
              </p>
            }
          />
        ))}
      </ul>
      <aside className="summary" aria-labelledby="summary-title">
        <h2 id="summary-title" className="h3">
          {t('store.order.summary')}
        </h2>
        <dl className="facts">
          <div>
            <dt>{t('store.order.statusLabel')}</dt>
            <dd>
              <span className={`status status--${status}`} role="status">
                {t(`store.order.status.${status}`)}
              </span>
            </dd>
          </div>
          <div>
            <dt>{t('store.order.number')}</dt>
            <dd className="facts__code">{orderId}</dd>
          </div>
          <div>
            <dt>{t('store.order.placedAt')}</dt>
            <dd>{formatDate(order.placedAt, locale)}</dd>
          </div>
        </dl>
        <Totals totals={order} />
        {status === 'placed' && (
          <CancelOrder
            order={order}
            isPending={isPending}
            isCancelling={isPending && variables?.transition === 'cancel'}
            onAsk={forgetAction}
            onConfirm={() => advance({ orderId, transition: 'cancel' })}
            onFocusLost={onButtonGone}
          />
        )}
        <div className="note" role="status">
          {failure && <p className="note--alert">{t(`store.order.failure.${failure}`)}</p>}
        </div>
      </aside>
      <section className="demo-box" aria-labelledby="demo-title">
        <h2 id="demo-title" className="h3">
          {t('store.order.demo.title')}
        </h2>
        <p className="body">{t('store.order.demo.body')}</p>
        <div className="actions">
          {step('fulfill', status === 'placed')}
          {step('deliver', status === 'fulfilled')}
        </div>
      </section>
    </div>
  );
}
