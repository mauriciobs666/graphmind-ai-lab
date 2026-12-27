import { useTranslation } from 'react-i18next';
import type { Totals as TotalsData } from '../../api/endpoints';
import { formatPrice } from '../../i18n/format';

/** Subtotal, shipping and total as the server worked them out. */
export function Totals({ totals }: { totals: TotalsData }) {
  const { t } = useTranslation();
  return (
    <dl className="sum">
      <div>
        <dt>{t('store.totals.subtotal')}</dt>
        <dd>{formatPrice(totals.subtotal)}</dd>
      </div>
      <div>
        <dt>{t('store.totals.shipping')}</dt>
        <dd>{totals.shipping > 0 ? formatPrice(totals.shipping) : t('store.totals.free')}</dd>
      </div>
      <div className="sum__total">
        <dt>{t('store.totals.total')}</dt>
        <dd>{formatPrice(totals.total)}</dd>
      </div>
    </dl>
  );
}
