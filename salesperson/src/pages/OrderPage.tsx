import { useTranslation } from 'react-i18next';
import { PlaceholderPage } from './PlaceholderPage';

export function OrderPage() {
  const { t } = useTranslation();
  return <PlaceholderPage heading={t('store.page.order')} />;
}
