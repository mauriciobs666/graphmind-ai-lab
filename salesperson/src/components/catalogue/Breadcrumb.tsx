import { Fragment } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { APP_PATHS } from '../../routePaths';

interface BreadcrumbProps {
  /** The pages between the front page and this one. */
  parents?: ReadonlyArray<{ path: string; label: string }>;
  current: string;
}

export function Breadcrumb({ parents = [], current }: BreadcrumbProps) {
  const { t } = useTranslation();
  return (
    <nav className="crumbs" aria-label={t('store.crumbs.label')}>
      {[{ path: APP_PATHS.home, label: t('store.crumbs.home') }, ...parents].map((page) => (
        <Fragment key={page.path}>
          <Link to={page.path}>{page.label}</Link>
          <span aria-hidden="true">/</span>
        </Fragment>
      ))}
      <span aria-current="page">{current}</span>
    </nav>
  );
}
