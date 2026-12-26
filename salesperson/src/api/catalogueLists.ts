// What the storefront pages show of the catalogue, and in which order.
import type { CatalogueProduct } from './catalogue';

type Compare = (a: CatalogueProduct, b: CatalogueProduct) => number;

// Names are English in every language of the shop, so they sort as English.
const byName: Compare = (a, b) => a.name.localeCompare(b.name, 'en');

/** The orders of the product list; the key is the address's `sort`. */
const SORTS = {
  /** Featured products first, the rest as the server lists them. */
  featured: (a, b) => (a.featuredRank ?? Infinity) - (b.featuredRank ?? Infinity) || 0,
  'price-asc': (a, b) => a.price - b.price || byName(a, b),
  'price-desc': (a, b) => b.price - a.price || byName(a, b),
  name: byName,
} satisfies Record<string, Compare>;

export type SortKey = keyof typeof SORTS;

export const SORT_KEYS = Object.keys(SORTS) as SortKey[];
export const DEFAULT_SORT: SortKey = 'featured';

/** The address's `sort`; anything unknown is the default order. */
export function sortKeyFrom(value: string | null): SortKey {
  return SORT_KEYS.find((key) => key === value) ?? DEFAULT_SORT;
}

export function sortProducts(products: readonly CatalogueProduct[], sort: SortKey) {
  return [...products].sort(SORTS[sort]);
}

export function featuredProducts(products: readonly CatalogueProduct[], limit: number) {
  return sortProducts(products, 'featured')
    .filter(({ featuredRank }) => featuredRank !== null)
    .slice(0, limit);
}

/** `product.relatedIds` in their own order, without any the shop does not have. */
export function relatedProducts(product: CatalogueProduct, products: readonly CatalogueProduct[]) {
  return product.relatedIds.flatMap(
    (id) => products.find(({ productId }) => productId === id && id !== product.productId) ?? [],
  );
}
