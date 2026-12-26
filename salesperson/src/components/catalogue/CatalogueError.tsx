// The catalogue could not be read. Every storefront page shows this in place of
// its products; the rest of the page stays.
import { type MouseEvent } from 'react';
import { useTranslation } from 'react-i18next';

export function CatalogueError({ onRetry }: { onRetry: () => void }) {
  const { t } = useTranslation();

  function handleClick(event: MouseEvent) {
    // This button goes away while the shop tries again, so the focus moves on.
    // Not to the heading, which the product page replaces along the way.
    event.currentTarget.closest('main')?.focus({ preventScroll: true });
    onRetry();
  }

  return (
    <div className="empty" role="alert">
      <p className="h3">{t('store.catalogue.errorTitle')}</p>
      <p className="body">{t('store.catalogue.errorBody')}</p>
      <button type="button" className="btn btn--primary" onClick={handleClick}>
        {t('store.catalogue.retry')}
      </button>
    </div>
  );
}
