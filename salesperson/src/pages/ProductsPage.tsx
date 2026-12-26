// The product list. The category and the order live in the address, so a list
// can be linked, reloaded and gone back to.
import { useTranslation } from 'react-i18next';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { categoriesOf, useCatalogue } from '../api/catalogue';
import { DEFAULT_SORT, SORT_KEYS, type SortKey, sortKeyFrom, sortProducts } from '../api/catalogueLists';
import { Breadcrumb } from '../components/catalogue/Breadcrumb';
import { CatalogueError } from '../components/catalogue/CatalogueError';
import { ProductGrid, ProductGridSkeleton } from '../components/catalogue/ProductGrid';
import { useLocale } from '../i18n/useLocale';
import { usePageTitle } from '../layout/usePageTitle';
import { productsPath } from '../routePaths';
import { SHOP_NAME } from '../shop';

const SKELETON_COUNT = 8;
/** Lengths of the shapes that keep the filters' room until they are here. */
const FILTER_SHAPES = ['6.5rem', '6.5rem', '4.5rem', '6.5rem', '5.5rem', '5.5rem', '7rem', '5rem'];

/** The list's address, without what is the default anyway. */
const listPath = (category: string, sort: SortKey) =>
  productsPath(category, sort === DEFAULT_SORT ? undefined : sort);

export function ProductsPage() {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const { data, isError, refetch } = useCatalogue(locale);

  const category = params.get('cat') ?? '';
  const sort = sortKeyFrom(params.get('sort'));
  const categories = categoriesOf(data?.products ?? []);
  const chosen = categories.find((entry) => entry.category === category);
  const isUnknown = Boolean(data && category && !chosen);
  const shown = sortProducts(
    (data?.products ?? []).filter((product) => !category || product.category === category),
    sort,
  );

  // A category's translated name comes with the catalogue.
  let heading = chosen?.label ?? t('store.list.heading');
  if (!category) heading = t('store.page.products');
  else if (isUnknown) heading = t('store.list.unknownHeading');
  usePageTitle(heading);

  let blurb = t('store.list.blurbAll', { shop: SHOP_NAME });
  if (category) blurb = isUnknown ? '' : t(`store.list.blurb.${category}`, { defaultValue: '' });
  // Before the catalogue is here too, so that nothing moves when it comes.
  const hasSort = data ? shown.length > 0 : !isError;

  return (
    <div className="container page">
      <Breadcrumb current={heading} />
      <div className="page__head">
        <div>
          <h1 className="h1" tabIndex={-1}>
            {heading}
          </h1>
          {blurb && <p className="lead lead--sm">{blurb}</p>}
        </div>
        {hasSort && (
          <div className="sortbox">
            <label htmlFor="sort">{t('store.list.sortLabel')}</label>
            <select
              id="sort"
              value={sort}
              onChange={(event) =>
                navigate(listPath(category, event.target.value as SortKey), {
                  preventScrollReset: true,
                })
              }
            >
              {SORT_KEYS.map((key) => (
                <option key={key} value={key}>
                  {t(`store.list.sort.${key}`)}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {!isError && (
        <div className="toolbar">
          <ul className="filters" role="list" aria-label={t('store.list.filterLabel')}>
            {[{ category: '', label: t('store.list.filterAll') }, ...categories].map((entry) => {
              const isOn = entry.category === category;
              return (
                <li key={entry.category}>
                  <Link
                    className={isOn ? 'filter is-on' : 'filter'}
                    to={listPath(entry.category, sort)}
                    aria-current={isOn ? 'true' : undefined}
                    preventScrollReset
                  >
                    {entry.label}
                  </Link>
                </li>
              );
            })}
            {!data &&
              FILTER_SHAPES.map((width, index) => (
                <li key={index} className="filter filter--shape" style={{ width }} aria-hidden="true">
                  {'\u00a0'}
                </li>
              ))}
          </ul>
          <p className="result-count" role="status">
            {data ? t('store.list.count', { count: shown.length }) : t('store.catalogue.loading')}
          </p>
        </div>
      )}

      {isError && <CatalogueError onRetry={() => void refetch()} />}
      {!data && !isError && <ProductGridSkeleton count={SKELETON_COUNT} />}
      {shown.length > 0 && <ProductGrid products={shown} label={heading} headingLevel="h2" />}
      {data && shown.length === 0 && (
        <div className="empty">
          <p className="body">{t(isUnknown ? 'store.list.unknownBody' : 'store.list.empty')}</p>
          {isUnknown && (
            <Link className="btn btn--primary" to={listPath('', sort)}>
              {t('store.list.seeAll')}
            </Link>
          )}
        </div>
      )}
    </div>
  );
}
