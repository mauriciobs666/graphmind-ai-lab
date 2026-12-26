// The parts of the orders that the real catalogue does not show, because the
// server happens to list its products in a way that hides them.
import { expect, it } from 'vitest';
import type { CatalogueProduct } from './catalogue';
import { type SortKey, relatedProducts, sortProducts } from './catalogueLists';

const product = (name: string, price: number, rest: Partial<CatalogueProduct> = {}) =>
  ({ productId: name, name, price, featuredRank: null, relatedIds: [], ...rest }) as unknown as CatalogueProduct;

it.each([
  ['price-asc', ['alpha', 'Beta', 'Gamma', 'Delta']],
  ['price-desc', ['Delta', 'alpha', 'Beta', 'Gamma']],
  ['name', ['alpha', 'Beta', 'Delta', 'Gamma']],
  ['featured', ['Delta', 'Gamma', 'Beta', 'alpha']],
] as Array<[SortKey, string[]]>)('%s: equal prices go by name, whatever order they came in', (sort, names) => {
  const products = [product('Gamma', 5), product('Beta', 5), product('alpha', 5), product('Delta', 9, { featuredRank: 1 })];
  expect(sortProducts(products, sort).map(({ name }) => name)).toEqual(names);
  expect(products[0].name).toBe('Gamma'); // the cached catalogue stays as it was
});

it('a product is never related to itself', () => {
  const beta = product('Beta', 5, { relatedIds: ['Beta', 'Gamma'] });
  expect(relatedProducts(beta, [beta, product('Gamma', 5)]).map(({ name }) => name)).toEqual(['Gamma']);
});
