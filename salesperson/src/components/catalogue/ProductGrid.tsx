import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import type { CatalogueProduct } from '../../api/catalogue';
import { formatPrice } from '../../i18n/format';
import { productPath } from '../../routePaths';
import { ProductBadge } from './ProductBadge';
import { ProductPhoto } from './ProductPhoto';

interface ProductGridProps {
  products: readonly CatalogueProduct[];
  /** The list's name for screen readers. */
  label: string;
  /** One below the heading the grid stands under. */
  headingLevel: 'h2' | 'h3';
}

export function ProductGrid({ products, label, headingLevel: Heading }: ProductGridProps) {
  return (
    <ul className="grid" role="list" aria-label={label}>
      {products.map((product) => (
        <li key={product.productId} className="card-wrap">
          <article className="card">
            <div className="card__media">
              <ProductPhoto product={product} />
              <ProductBadge badge={product.badge} />
            </div>
            <div className="card__body">
              <p className="eyebrow">{product.categoryLabel}</p>
              <Heading className="card__title">
                <Link className="card__link" to={productPath(product.productId)}>
                  {product.name}
                </Link>
              </Heading>
              <p className="card__tag">{product.tagline}</p>
              <p className="price">{formatPrice(product.price)}</p>
            </div>
          </article>
        </li>
      ))}
    </ul>
  );
}

/** The grid's shape while the catalogue loads, close to its final height. */
export function ProductGridSkeleton({ count }: { count: number }) {
  const { t } = useTranslation();
  return (
    <>
      <p className="sr-only">{t('store.catalogue.loading')}</p>
      <div className="grid" aria-hidden="true">
        {Array.from({ length: count }, (_, i) => (
          <div key={i} className="card-wrap">
            <div className="card">
              <div className="frame" />
              <div className="card__body skeleton-lines" />
            </div>
          </div>
        ))}
      </div>
    </>
  );
}
