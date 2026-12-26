import { useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import { SHOP_NAME } from '../shop';

/** Sets the browser tab's title. Without `page`, the front page's own. */
export function usePageTitle(page?: string): void {
  const { t } = useTranslation();
  const title = page
    ? t('store.title.page', { page, shop: SHOP_NAME })
    : t('store.title.home', { shop: SHOP_NAME });
  useEffect(() => {
    document.title = title;
  }, [title]);
}
