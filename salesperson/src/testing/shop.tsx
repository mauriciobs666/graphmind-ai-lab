// Test support: the app's real routes over a stubbed `fetch` that answers with
// the contract of docs/plans/cyber-storefront.md §3.3.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { configure, render } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { RouterProvider, createMemoryRouter } from 'react-router-dom';
import { vi } from 'vitest';
import type { Catalogue, CatalogueProduct } from '../api/catalogue';
import i18n from '../i18n/config';
import { I18nProvider } from '../i18n/Provider';
import { routes } from '../routes';
import { SessionProvider } from '../session/SessionContext';
import { saveParticipantSession } from '../session/storage';
import { FakeShop, type FakeVisitor, type ShopAnswer, type ShopRequest } from './fakeShop';

// The default of one second is too short on a busy machine.
configure({ asyncUtilTimeout: 10_000 });

// jsdom has `<dialog>` without its methods. Only what tests can see of them; the
// focus they move and the page they close off are in `tests/e2e/visitor.spec.ts`.
HTMLDialogElement.prototype.showModal ??= function showModal(this: HTMLDialogElement) {
  this.open = true;
};
HTMLDialogElement.prototype.close ??= function close(this: HTMLDialogElement) {
  if (!this.open) return;
  this.open = false;
  setTimeout(() => this.dispatchEvent(new Event('close')));
};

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

/** What a request meets instead of the shop's answer. `answer()` gives the shop's,
 * and has its effect: called and thrown away, the answer was lost on the way. */
export type Intercept = (
  request: ShopRequest,
  answer: () => ShopAnswer,
) => ShopAnswer | undefined | Promise<ShopAnswer | undefined>;

/** Stubs `fetch` with `shop`; returns the requests it got. */
export function serveShop(shop: FakeShop, intercept: Intercept = () => undefined): ShopRequest[] {
  const requests: ShopRequest[] = [];
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, 'http://shop.test');
      const request: ShopRequest = {
        method: init?.method ?? 'GET',
        path: url.pathname,
        query: url.searchParams,
        authorization: new Headers(init?.headers).get('Authorization'),
        body: init?.body ? JSON.parse(String(init.body)) : undefined,
      };
      requests.push(request);
      const answer = () => shop.answer(request);
      // Cancelled requests end like a browser's, whatever the shop does.
      const cancelled = new Promise<never>((_, reject) => {
        const { signal } = init ?? {};
        const cancel = () => reject(new DOMException('Aborted', 'AbortError'));
        if (signal?.aborted) cancel();
        signal?.addEventListener('abort', cancel);
      });
      const { status, body } = await Promise.race([
        cancelled,
        Promise.resolve(intercept(request, answer)).then((other) => other ?? answer()),
      ]);
      return new Response(JSON.stringify(body), { status });
    }),
  );
  return requests;
}

/** `serveShop` with one visitor, `Bearer p-1.tok-1`; returns the calls as
 * `[path?query, Authorization]`. */
export function startShopServer({
  cart = [],
  cartProduct,
  catalogue = catalogueIn,
  refuseCredentials = false,
}: ShopServer = {}) {
  const shop = new FakeShop(catalogueIn);
  const visitor = shop.join('Ada', 'en', { participantId: 'p-1', token: 'tok-1' });
  cart.forEach((quantity, i) => visitor.cart.set(`p${i}`, quantity));
  if (cartProduct) visitor.cart.set(cartProduct.productId, cartProduct.quantity);
  if (refuseCredentials) shop.resetEveryone();
  const calls: Array<[string, string | null]> = [];
  serveShop(shop, async ({ path, query, authorization }) => {
    calls.push([query.size > 0 ? `${path}?${query}` : path, authorization]);
    if (path !== '/shop/api/catalog') return undefined;
    return { status: 200, body: await catalogue(query.get('language') ?? '') };
  });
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
  const queryClient = new QueryClient();
  render(
    <I18nProvider>
      <QueryClientProvider client={queryClient}>
        <SessionProvider>
          <RouterProvider router={router} />
        </SessionProvider>
      </QueryClientProvider>
    </I18nProvider>,
  );
  return { router, queryClient, user: userEvent.setup() };
}

/** `catalogueIn` with prices whose lines, subtotals and totals all differ. */
export function pricedCatalogueIn(language: string): Catalogue {
  const { products, policies } = catalogueIn(language);
  const prices: Record<string, number> = { mouse: 40.25, speaker: 27.5, camera: 1_299 };
  return {
    products: products.map((entry) => ({
      ...entry,
      name: `The ${entry.productId}`,
      price: prices[entry.productId] ?? entry.price,
    })),
    policies,
  };
}

/** `pricedCatalogueIn` after every price has gone up: no price in a cart or an order that
 * the shop has worked out before is in it. */
export function dearerCatalogueIn(language: string): Catalogue {
  const { products, policies } = pricedCatalogueIn(language);
  return { products: products.map((entry) => ({ ...entry, price: entry.price + 3 })), policies };
}

/** The pages for a visitor with a name, `Ada`, over a shop in memory. */
export async function openAsVisitor(
  path: string,
  {
    before,
    intercept,
    language = 'en',
    phone,
  }: {
    /** What the shop and the visitor went through before. */
    before?: (shop: FakeShop, visitor: FakeVisitor) => unknown;
    intercept?: (shop: FakeShop, visitor: FakeVisitor) => Intercept;
    language?: string;
    phone?: boolean;
  } = {},
) {
  const shop = new FakeShop(pricedCatalogueIn);
  shop.hasAgent = true;
  const visitor = shop.join('Ada', language);
  before?.(shop, visitor);
  const { participantId, token, displayName } = visitor;
  saveParticipantSession({ participantId, token, displayName, language });
  await i18n.changeLanguage(language);
  const requests = serveShop(shop, intercept?.(shop, visitor));
  return { shop, visitor, requests, ...renderShop(path, { phone }) };
}
