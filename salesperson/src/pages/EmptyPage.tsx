// What a page about the visitor shows when there is nothing on it yet.
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { productsPath } from '../routePaths';

export function EmptyPage({ title, body }: { title: string; body: string }) {
  const { t } = useTranslation();
  return (
    <div className="empty">
      <p className="h3">{title}</p>
      <p className="body">{body}</p>
      <Link className="btn btn--primary" to={productsPath()}>
        {t('store.cart.browse')}
      </Link>
    </div>
  );
}
