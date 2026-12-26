// Test support: the app's real routes over a stubbed `fetch` that answers with
// the contract of docs/plans/cyber-storefront.md §3.3.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { configure, render } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RouterProvider, createMemoryRouter } from 'react-router-dom';
import { vi } from 'vitest';
import type { Catalogue, CatalogueProduct } from '../api/catalogue';
import { I18nProvider } from '../i18n/Provider';
import { routes } from '../routes';
import { SessionProvider } from '../session/SessionContext';

// The default of one second is too short on a busy machine.
configure({ asyncUtilTimeout: 10_000 });

const LABELS: Record<string, Record<string, string>> = {
  Audio: { en: 'Audio', 'pt-BR': 'Áudio', es: 'Audio' },
  Peripherals: { en: 'Peripherals', 'pt-BR': 'Periféricos', es: 'Periféricos' },
  Cameras: { en: 'Cameras', 'pt-BR': 'Câmeras', es: 'Cámaras' },
};

function product(productId: string, category: string, language: string): CatalogueProduct {
  return {
    productId,
    name: productId,
    category,
    categoryLabel: LABELS[category][language],
    price: 10,
    imageUrl: null,
    imageAlt: '',
    badge: null,
    featuredRank: null,
    relatedIds: [],
    tagline: '',
    description: '',
    specs: [],
  };
}

export function catalogueIn(language: string): Catalogue {
  return {
    products: [
      product('speaker', 'Audio', language),
      product('camera', 'Cameras', language),
      product('mouse', 'Peripherals', language),
      product('keyboard', 'Peripherals', language),
      product('monitor-cable', 'Peripherals', language),
      product('headphones', 'Audio', language),
    ],
    policies: { freeShippingFrom: 150, shippingCharge: 15, returnDays: 30, warrantyYears: 2 },
  };
}

export interface ShopServer {
  /** Pieces per line in the cart of `Bearer p-1.tok-1`. */
  cart?: number[];
  /** The product in the cart of `Bearer p-1.tok-1`, with its pieces. */
  cartProduct?: { productId: string; quantity: number };
  /** The catalogue to answer with; `catalogueIn` unless given. A rejected or
   * pending promise is a failing or slow server. */
  catalogue?: (language: string) => Catalogue | Promise<Catalogue>;
  /** `/state` refuses every credential, as after "Reset everyone". */
  refuseCredentials?: boolean;
}

/** Stubs `fetch`; returns the calls it got as `[path?query, Authorization]`. */
export function startShopServer({
  cart = [],
  cartProduct,
  catalogue = catalogueIn,
  refuseCredentials = false,
}: ShopServer = {}) {
  const calls: Array<[string, string | null]> = [];
  const reply = (status: number, body: unknown) => new Response(JSON.stringify(body), { status });
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const authorization = new Headers(init?.headers).get('Authorization');
      calls.push([input, authorization]);
      const url = new URL(input, 'http://shop.test');
      if (url.pathname === '/shop/api/catalog') {
        return reply(200, await catalogue(url.searchParams.get('language') ?? ''));
      }
      if (url.pathname === '/shop/api/state') {
        if (refuseCredentials || authorization !== 'Bearer p-1.tok-1') {
          return reply(401, { error: 'invalid_token' });
        }
        return reply(200, {
          profile: { name: 'Ada', deliveryAddress: null },
          cart: {
            items: [
              ...cart.map((quantity, i) => ({ productId: `p${i}`, name: `P${i}`, quantity, price: 1 })),
              ...(cartProduct ? [{ ...cartProduct, name: 'P', price: 1 }] : []),
            ],
            subtotal: 0,
            shipping: 0,
            total: 0,
          },
          order: null,
          turn: { state: 'idle', queuePosition: 0, lastTurn: null },
        });
      }
      return reply(500, { error: 'unexpected_in_test' });
    }),
  );
  return calls;
}

/** Renders the real route table at `path`. jsdom has neither scrolling nor
 * media queries, so both are stubbed; `phone` answers the phone query. */
export function renderShop(path: string, { phone = false } = {}) {
  vi.stubGlobal('scrollTo', vi.fn());
  vi.stubGlobal('matchMedia', () => ({
    matches: phone,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  render(
    <I18nProvider>
      <QueryClientProvider client={new QueryClient()}>
        <SessionProvider>
          <RouterProvider router={router} />
        </SessionProvider>
      </QueryClientProvider>
    </I18nProvider>,
  );
  return { router, user: userEvent.setup() };
}
