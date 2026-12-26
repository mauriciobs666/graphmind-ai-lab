// Every URL this SPA mounts. The router is given `basename="/shop"` (the
// FastAPI mount point), so these are paths inside that mount, not full URLs.
export const APP_PATHS = {
  /** The front page. */
  home: '/',
  /** Where a visitor lands when their credential is cleared: the front page. */
  participant: '/',
  products: '/products',
  product: '/product/:productId',
  cart: '/cart',
  order: '/order',
  profile: '/profile',
  /** Presenter key entry, and the roster once a presenter session exists. */
  presenter: '/presenter',
} as const;

/** The product list, filtered when `category` is given: the catalogue's
 * untranslated `category`, so a link means the same in every language. */
export function productsPath(category?: string, sort?: string): string {
  const query = new URLSearchParams();
  if (category) query.set('cat', category);
  if (sort) query.set('sort', sort);
  return query.size > 0 ? `${APP_PATHS.products}?${query}` : APP_PATHS.products;
}

export function productPath(productId: string): string {
  return APP_PATHS.product.replace(':productId', encodeURIComponent(productId));
}
