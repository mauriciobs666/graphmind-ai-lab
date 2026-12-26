// The shop's real content file (`falkor-chat/scripts/data/catalog.json`) as
// `GET /shop/api/catalog` answers with it, for unit and browser tests.
import type { Catalogue, CatalogueProduct } from '../api/catalogue.ts';

export type Language = 'en' | 'pt-BR' | 'es';

type ProductText = Pick<
  CatalogueProduct,
  'categoryLabel' | 'tagline' | 'description' | 'specs' | 'imageAlt'
>;

export interface CatalogueFile {
  products: Array<
    Pick<CatalogueProduct, 'productId' | 'name' | 'category' | 'price' | 'relatedIds'> &
      Partial<Pick<CatalogueProduct, 'badge' | 'featuredRank'>> & {
        text: Record<Language, ProductText>;
      }
  >;
}

export function catalogueFrom(file: CatalogueFile, language: Language): Catalogue {
  return {
    products: file.products
      .map(({ text, ...product }) => ({
        badge: null,
        featuredRank: null,
        imageUrl: `/shop/products/${product.productId}.jpg`,
        ...product,
        ...text[language],
      }))
      // Cheapest first, equal prices by id: the server's order.
      .sort((a, b) => a.price - b.price || (a.productId < b.productId ? -1 : 1)),
    policies: { freeShippingFrom: 150, shippingCharge: 15, returnDays: 30, warrantyYears: 2 },
  };
}
