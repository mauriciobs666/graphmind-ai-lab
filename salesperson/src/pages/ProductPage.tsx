import { useTranslation } from 'react-i18next';
import { Link, useParams } from 'react-router-dom';
import { type Catalogue, type CatalogueProduct, useCatalogue } from '../api/catalogue';
import { relatedProducts } from '../api/catalogueLists';
import { Breadcrumb } from '../components/catalogue/Breadcrumb';
import { BuyForm } from '../components/catalogue/BuyForm';
import { CatalogueError } from '../components/catalogue/CatalogueError';
import { ProductBadge } from '../components/catalogue/ProductBadge';
import { ProductGrid } from '../components/catalogue/ProductGrid';
import { ProductPhoto } from '../components/catalogue/ProductPhoto';
import { ShopPolicies } from '../components/catalogue/ShopPolicies';
import { formatPrice } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';
import { usePageTitle } from '../layout/usePageTitle';
import { productsPath } from '../routePaths';

export function ProductPage() {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const { productId } = useParams();
  const { data, isError, refetch } = useCatalogue(locale);
  const product = data?.products.find((entry) => entry.productId === productId);

  const isUnknown = Boolean(data && !product);
  const heading =
    product?.name ?? t(isUnknown ? 'store.product.unknownHeading' : 'store.page.product');
  usePageTitle(heading);

  if (data && product) return <ProductDetail key={productId} product={product} catalogue={data} />;

  return (
    <div className={isUnknown || isError ? 'container page' : 'container page page--loading'}>
      {isUnknown || isError ? (
        <>
          <h1 className="h1 h1--alone" tabIndex={-1}>
            {heading}
          </h1>
          {isError ? (
            <CatalogueError onRetry={() => void refetch()} />
          ) : (
            <div className="empty">
              <p className="body">{t('store.product.unknownBody')}</p>
              <Link className="btn btn--primary" to={productsPath()}>
                {t('store.list.seeAll')}
              </Link>
            </div>
          )}
        </>
      ) : (
        <ProductSkeleton heading={heading} />
      )}
    </div>
  );
}

function ProductSkeleton({ heading }: { heading: string }) {
  const { t } = useTranslation();
  return (
    <>
      <p className="crumbs" role="status">
        {t('store.product.loading')}
      </p>
      <div className="detail">
        <div className="detail__art" aria-hidden="true">
          <div className="frame frame--detail" />
        </div>
        <div className="detail__panel">
          <h1 className="h1" tabIndex={-1}>
            {heading}
          </h1>
        </div>
      </div>
    </>
  );
}

function ProductDetail({ product, catalogue }: { product: CatalogueProduct; catalogue: Catalogue }) {
  const { t } = useTranslation();
  const related = relatedProducts(product, catalogue.products);
  return (
    <div className="container page">
      <Breadcrumb
        parents={[{ path: productsPath(product.category), label: product.categoryLabel }]}
        current={product.name}
      />
      <div className="detail">
        <div className="detail__art">
          <ProductPhoto product={product} className="frame--detail" isMain />
          <ProductBadge badge={product.badge} large />
        </div>
        <div className="detail__panel">
          <p className="eyebrow">{product.categoryLabel}</p>
          <h1 className="h1" tabIndex={-1}>
            {product.name}
          </h1>
          <p className="lead lead--sm">{product.tagline}</p>
          <p className="price price--xl">{formatPrice(product.price)}</p>
          <BuyForm product={product} />
          <ShopPolicies policies={catalogue.policies} className="perks perks--col" />
        </div>
      </div>
      <div className="detail__more">
        <section aria-labelledby="about-title">
          <h2 id="about-title" className="h3">
            {t('store.product.about')}
          </h2>
          <p className="body">{product.description}</p>
        </section>
        <section aria-labelledby="specs-title">
          <h2 id="specs-title" className="h3">
            {t('store.product.specs')}
          </h2>
          <dl className="specs">
            {product.specs.map(({ label, value }) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>
      {related.length > 0 && (
        <section className="section section--tight" aria-labelledby="related-title">
          <h2 id="related-title" className="h2">
            {t('store.product.related')}
          </h2>
          <ProductGrid products={related} label={t('store.product.related')} headingLevel="h3" />
        </section>
      )}
    </div>
  );
}
