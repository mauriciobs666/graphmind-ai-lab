// Shipping, returns and warranty, as the server states them.
import { useTranslation } from 'react-i18next';
import type { Catalogue } from '../../api/catalogue';
import { formatRuleAmount } from '../../i18n/format';

interface ShopPoliciesProps {
  /** Undefined while the catalogue loads; the lines keep their room. */
  policies: Catalogue['policies'] | undefined;
  className: string;
}

export function ShopPolicies({ policies, className }: ShopPoliciesProps) {
  const { t } = useTranslation();
  if (!policies) return <div className={className} aria-hidden="true" />;
  return (
    <ul className={className} role="list">
      <li>
        {t('store.policy.freeShipping', { amount: formatRuleAmount(policies.freeShippingFrom) })}
      </li>
      <li>{t('store.policy.returns', { count: policies.returnDays })}</li>
      <li>{t('store.policy.warranty', { count: policies.warrantyYears })}</li>
    </ul>
  );
}
