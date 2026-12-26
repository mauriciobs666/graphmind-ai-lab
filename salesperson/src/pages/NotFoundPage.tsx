import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { usePageTitle } from '../layout/usePageTitle';
import { APP_PATHS } from '../routePaths';

export function NotFoundPage() {
  const { t } = useTranslation();
  usePageTitle(t('store.notFound.title'));
  return (
    <div className="container page">
      <div className="empty">
        <h1 className="h1" tabIndex={-1}>
          {t('store.notFound.heading')}
        </h1>
        <p className="body">{t('store.notFound.body')}</p>
        <Link className="btn btn--primary" to={APP_PATHS.home}>
          {t('store.notFound.cta')}
        </Link>
      </div>
    </div>
  );
}
