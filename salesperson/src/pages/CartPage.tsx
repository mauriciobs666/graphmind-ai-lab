import { useTranslation } from 'react-i18next';
import { PlaceholderPage } from './PlaceholderPage';

export function CartPage() {
  const { t } = useTranslation();
  return <PlaceholderPage heading={t('store.page.cart')} />;
}
