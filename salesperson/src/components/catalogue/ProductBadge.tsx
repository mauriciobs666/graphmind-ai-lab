import { useTranslation } from 'react-i18next';
import type { CatalogueProduct } from '../../api/catalogue';

export function ProductBadge({ badge, large }: Pick<CatalogueProduct, 'badge'> & { large?: boolean }) {
  const { t } = useTranslation();
  if (!badge) return null;
  return (
    <span className={large ? 'badge badge--lg' : 'badge'}>{t(`store.badge.${badge}`)}</span>
  );
}
