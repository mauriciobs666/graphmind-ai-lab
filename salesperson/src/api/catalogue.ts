// The storefront's public catalogue: `GET /shop/api/catalog?language=`, the one
// read that carries no credential (docs/plans/cyber-storefront.md §3.3).
// `./endpoints.ts`'s `getCatalog` is the old, credentialed form of the same
// route and goes with the old catalogue panel.
import { type UseQueryResult, keepPreviousData, useQuery } from '@tanstack/react-query';
import { ApiError, apiFetch } from './client';

export interface CatalogueProduct {
  productId: string;
  name: string;
  /** Untranslated; the key used in links and filters. */
  category: string;
  /** `category` in the requested language. */
  categoryLabel: string;
  price: number;
  imageUrl: string | null;
  imageAlt: string;
  badge: 'bestseller' | 'new' | null;
  featuredRank: number | null;
  relatedIds: string[];
  tagline: string;
  description: string;
  specs: Array<{ label: string; value: string }>;
}

export interface Catalogue {
  products: CatalogueProduct[];
  policies: {
    freeShippingFrom: number;
    shippingCharge: number;
    returnDays: number;
    warrantyYears: number;
  };
}

export function useCatalogue(language: string): UseQueryResult<Catalogue, Error> {
  return useQuery<Catalogue, Error>({
    queryKey: ['catalogue', language],
    queryFn: ({ signal }) =>
      apiFetch<Catalogue>({
        method: 'GET',
        path: '/shop/api/catalog',
        credential: 'none',
        query: { language },
        signal,
      }),
    staleTime: Number.POSITIVE_INFINITY, // it changes only when the shop is re-seeded
    placeholderData: keepPreviousData, // the old language stays until the new one is here
    retry: (failures, error) => error instanceof ApiError && error.status >= 500 && failures < 2,
  });
}

export interface CatalogueCategory {
  category: string;
  label: string;
  count: number;
}

/** The catalogue's categories, largest first. */
export function categoriesOf(products: readonly CatalogueProduct[]): CatalogueCategory[] {
  const byKey = new Map<string, CatalogueCategory>();
  for (const { category, categoryLabel } of products) {
    const seen = byKey.get(category);
    if (seen) seen.count += 1;
    else byKey.set(category, { category, label: categoryLabel, count: 1 });
  }
  return [...byKey.values()].sort(
    (a, b) => b.count - a.count || a.category.localeCompare(b.category, 'en'),
  );
}
