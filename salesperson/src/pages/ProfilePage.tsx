import { useTranslation } from 'react-i18next';
import { PlaceholderPage } from './PlaceholderPage';

export function ProfilePage() {
  const { t } = useTranslation();
  return <PlaceholderPage heading={t('store.page.profile')} />;
}
