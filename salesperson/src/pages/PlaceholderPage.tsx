// Stands in for a page that is not built yet. The last page to replace it
// deletes it, with its `store.page.placeholder` text.
import { useTranslation } from 'react-i18next';
import { usePageTitle } from '../layout/usePageTitle';

export function PlaceholderPage({ heading, title = heading }: { heading: string; title?: string | null }) {
  const { t } = useTranslation();
  usePageTitle(title ?? undefined);
  return (
    <div className="container page">
      <h1 className="h1" tabIndex={-1}>
        {heading}
      </h1>
      <p className="body">{t('store.page.placeholder')}</p>
    </div>
  );
}
