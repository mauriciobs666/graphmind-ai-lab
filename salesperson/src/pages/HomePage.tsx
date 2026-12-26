import { Trans, useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { type CatalogueProduct, categoriesOf, useCatalogue } from '../api/catalogue';
import { featuredProducts, sortProducts } from '../api/catalogueLists';
import { CatalogueError } from '../components/catalogue/CatalogueError';
import { ProductGrid, ProductGridSkeleton } from '../components/catalogue/ProductGrid';
import { ProductPhoto } from '../components/catalogue/ProductPhoto';
import { ShopPolicies } from '../components/catalogue/ShopPolicies';
import { formatPrice } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';
import { usePageTitle } from '../layout/usePageTitle';
import { productPath, productsPath } from '../routePaths';

// The products and the category the front page puts forward
// (docs/plans/cyber-storefront.md §3.7).
const HERO_ID = 'mechanical-keyboard-k200';
const SPOTLIGHT_ID = 'action-camera-4k';
const HERO_CATEGORY = 'Audio';
const FEATURED_COUNT = 4;
/** Only for the empty shapes shown while the catalogue loads. */
const CATEGORY_COUNT = 8;

export function HomePage() {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const { data, isError, refetch } = useCatalogue(locale);
  usePageTitle();

  const products = data?.products ?? [];
  const isLoading = !data && !isError;
  const hero = products.find(({ productId }) => productId === HERO_ID);
  const spotlight = products.find(({ productId }) => productId === SPOTLIGHT_ID);
  const featured = featuredProducts(products, FEATURED_COUNT);

  return (
    <>
      <section className="hero" aria-labelledby="hero-title">
        <div className="container hero__inner">
          <div className="hero__copy">
            <p className="eyebrow eyebrow--live">
              <span className="pulse" aria-hidden="true" />
              {t('store.front.eyebrow')}
            </p>
            <h1 id="hero-title" className="display" tabIndex={-1}>
              <Trans i18nKey="store.front.heading" components={{ glow: <span className="glow" /> }} />
            </h1>
            <p className="lead">{t('store.front.lead')}</p>
            <div className="actions">
              <Link className="btn btn--primary" to={productsPath()}>
                {t('store.front.shopAll')}
              </Link>
              <Link className="btn btn--ghost" to={productsPath(HERO_CATEGORY)}>
                {t('store.front.shopCategory')}
              </Link>
            </div>
            {!isError && <ShopPolicies policies={data?.policies} className="perks" />}
          </div>
          {isError && <CatalogueError onRetry={() => void refetch()} />}
          {isLoading && (
            <div className="hero__art" aria-hidden="true">
              <div className="frame frame--hero" />
            </div>
          )}
          {hero && (
            <div className="hero__art">
              <ProductPhoto product={hero} className="frame--hero" isMain />
              <Link className="chip" to={productPath(hero.productId)}>
                <span className="chip__label">{t('store.front.featuredChip')}</span>
                <span className="chip__name">{hero.name}</span>
                <span className="chip__price">{formatPrice(hero.price)}</span>
              </Link>
            </div>
          )}
        </div>
      </section>

      {(isLoading || products.length > 0) && <CategoryTiles products={products} />}

      {(isLoading || featured.length > 0) && (
        <section className="section" aria-labelledby="featured-title">
          <div className="container">
            <div className="section__head">
              <h2 id="featured-title" className="h2">
                {t('store.front.featured')}
              </h2>
              <Link className="more" to={productsPath()}>
                {t('store.front.viewAll')} <span aria-hidden="true">→</span>
              </Link>
            </div>
            {isLoading ? (
              <ProductGridSkeleton count={FEATURED_COUNT} />
            ) : (
              <ProductGrid
                products={featured}
                label={t('store.front.featured')}
                headingLevel="h3"
              />
            )}
          </div>
        </section>
      )}

      {spotlight && <Spotlight product={spotlight} />}
    </>
  );
}

/** Every category with its most prominent product. Without products, while the
 * catalogue loads, the tiles' empty shapes. */
function CategoryTiles({ products }: { products: readonly CatalogueProduct[] }) {
  const { t } = useTranslation();
  const byProminence = sortProducts(products, 'featured');
  return (
    <section className="section" aria-labelledby="categories-title">
      <div className="container">
        <div className="section__head">
          <h2 id="categories-title" className="h2">
            {t('store.front.categories')}
          </h2>
        </div>
        {products.length === 0 && (
          <div className="tiles" aria-hidden="true">
            {Array.from({ length: CATEGORY_COUNT }, (_, i) => (
              <div key={i} className="tile">
                <div className="frame" />
                <div className="tile__body">
                  <span className="tile__name">&nbsp;</span>
                  <span className="tile__count">&nbsp;</span>
                </div>
              </div>
            ))}
          </div>
        )}
        <ul className="tiles" role="list" hidden={products.length === 0}>
          {categoriesOf(products).map(({ category, label, count }) => (
            <li key={category}>
              <Link className="tile" to={productsPath(category)}>
                <div className="tile__media">
                  <ProductPhoto
                    product={byProminence.find((product) => product.category === category)!}
                    isDecorative
                  />
                </div>
                <div className="tile__body">
                  <span className="tile__name">{label}</span>{' '}
                  <span className="tile__count">{t('store.list.count', { count })}</span>
                </div>
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

function Spotlight({ product }: { product: CatalogueProduct }) {
  const { t } = useTranslation();
  return (
    <section className="section" aria-labelledby="spotlight-title">
      <div className="container">
        <div className="spotlight">
          <div className="spotlight__art">
            <ProductPhoto product={product} />
          </div>
          <div className="spotlight__copy">
            <p className="eyebrow">
              {t('store.front.spotlight')}
              {product.badge && ` · ${t(`store.badge.${product.badge}`)}`}
            </p>
            <h2 id="spotlight-title" className="h2 h2--lg">
              {product.name}
            </h2>
            <p className="lead">{product.description}</p>
            <dl className="mini-specs">
              {product.specs.slice(0, 4).map(({ label, value }) => (
                <div key={label}>
                  <dt>{label}</dt>
                  <dd>{value}</dd>
                </div>
              ))}
            </dl>
            <div className="actions">
              <Link className="btn btn--primary" to={productPath(product.productId)}>
                {t('store.front.seeProduct', { name: product.name })}
              </Link>
              <span className="price price--lg">{formatPrice(product.price)}</span>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
