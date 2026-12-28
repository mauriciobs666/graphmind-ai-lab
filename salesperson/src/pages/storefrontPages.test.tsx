// Front page, product list and product page over the shop's real content file.
// Expected names, prices and orders are written out here, not computed.
import { act, cleanup, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Catalogue } from '../api/catalogue';
import i18n from '../i18n/config';
import { saveParticipantSession } from '../session/storage';
import { realCatalogue } from '../testing/realCatalogue';
import { type ShopServer, renderShop, startShopServer } from '../testing/shop';

beforeEach(() => window.localStorage.clear());

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

function open(path: string, server: ShopServer = {}) {
  const calls = startShopServer({ catalogue: realCatalogue, ...server });
  return { calls, ...renderShop(path) };
}

const main = () => within(screen.getByRole('main'));
const h1 = (name: string) => main().findByRole('heading', { level: 1, name });
const list = (name: string) => main().findByRole('list', { name });
const cardNames = async (name: string) =>
  within(await list(name))
    .getAllByRole('heading')
    .map((heading) => heading.textContent);
const card = (name: string) => main().getByRole('link', { name }).closest('article')!;
const text = (element: Element | null) => element?.textContent ?? '';
const without = (change: (catalogue: Catalogue) => void) => (language: string) => {
  const catalogue = realCatalogue(language);
  change(catalogue);
  return catalogue;
};

const FEATURED = [
  'Noise Cancelling Headphones X3',
  'Mechanical Keyboard K200',
  'Smartwatch Series 5',
  'Action Camera 4K',
];

describe('the front page', () => {
  it('leads with the keyboard and shows the rules the server states', async () => {
    open('/', {
      catalogue: without((c) => {
        c.policies = { freeShippingFrom: 200, shippingCharge: 9, returnDays: 14, warrantyYears: 1 };
      }),
    });
    const hero = (await h1('Hardware for the night shift.')).closest('section')!;
    const chip = await within(hero).findByRole('link', { name: /Mechanical Keyboard K200/ });
    expect(chip).toHaveAttribute('href', '/product/mechanical-keyboard-k200');
    expect(chip).toHaveTextContent('$89.99');
    expect(within(hero).getByRole('img', { name: 'A mechanical computer keyboard' })).toHaveAttribute(
      'src',
      '/shop/products/mechanical-keyboard-k200.jpg',
    );
    for (const rule of ['Free shipping from $200', 'Returns within 14 days of delivery', '1-year warranty']) {
      expect(within(hero).getByText(rule)).toBeVisible();
    }
    expect(within(hero).getByRole('link', { name: 'Shop all gear' })).toHaveAttribute('href', '/products');
    expect(within(hero).getByRole('link', { name: 'Explore audio' })).toHaveAttribute(
      'href',
      '/products?cat=Audio',
    );
  });

  it('has a tile for each of the eight categories, with its number of products', async () => {
    open('/');
    const tiles = (await main().findByRole('heading', { name: 'Shop by category' })).closest('section')!;
    await within(tiles).findByRole('link', { name: 'Peripherals 4 products' });
    expect(within(tiles).getAllByRole('link').map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
      ['Peripherals 4 products', '/products?cat=Peripherals'],
      ['Accessories 3 products', '/products?cat=Accessories'],
      ['Audio 2 products', '/products?cat=Audio'],
      ['Wearables 2 products', '/products?cat=Wearables'],
      ['Cameras 1 product', '/products?cat=Cameras'],
      ['Displays 1 product', '/products?cat=Displays'],
      ['Smart Home 1 product', '/products?cat=Smart+Home'],
      ['Storage 1 product', '/products?cat=Storage'],
    ]);
    expect(tiles.querySelector('img')).toHaveAttribute('src', '/shop/products/mechanical-keyboard-k200.jpg');
  });

  it('shows the four featured products in their order, with badge, tagline and price', async () => {
    open('/');
    await main().findByText('Hush the room for up to 35 hours.');
    expect(await cardNames('Featured gear')).toEqual(FEATURED);
    const headphones = card(FEATURED[0]);
    for (const part of ['Best seller', 'Audio', 'Hush the room for up to 35 hours.', '$199.99']) {
      expect(within(headphones).getByText(part)).toBeVisible();
    }
    expect(within(card('Mechanical Keyboard K200')).getByText('New')).toBeVisible();
  });

  it('puts the camera in the spotlight', async () => {
    open('/');
    const spotlight = (await main().findByRole('heading', { level: 2, name: 'Action Camera 4K' })).closest(
      'section',
    )!;
    expect(spotlight).toHaveTextContent('Spotlight · New');
    expect(spotlight).toHaveTextContent('Electronic stabilization smooths out the bumps');
    expect(spotlight).toHaveTextContent('Water resistanceUp to 10 m, no housing');
    expect(spotlight).toHaveTextContent('$179.99');
    expect(within(spotlight).getByRole('link')).toHaveAttribute('href', '/product/action-camera-4k');
  });

  it('leaves out what the catalogue does not have', async () => {
    open('/', { catalogue: without((c) => (c.products = [])) });
    await main().findByText('Returns within 7 days of delivery');
    expect(main().getAllByRole('heading')).toHaveLength(1);
    expect(main().queryByRole('img')).toBeNull();
  });
});

const ALL_BY_PRICE = [
  'Gaming Mouse Pad XL',
  'Wireless Charging Pad',
  'Wireless Mouse Pro',
  'Laptop Stand Aluminum',
  'USB-C Hub 7-in-1',
  'Bluetooth Speaker Mini',
  'Webcam HD 1080p',
  'Fitness Tracker Band',
  'Mechanical Keyboard K200',
  'Smart Home Hub',
  'Portable SSD 1TB',
  'Action Camera 4K',
  'Noise Cancelling Headphones X3',
  'Smartwatch Series 5',
  '27-inch 4K Monitor',
];

describe('the product list', () => {
  it('shows all 15 products, the featured ones first, each with its price and photo', async () => {
    open('/products');
    await main().findByText('15 products');
    expect(await cardNames('All gear')).toEqual([
      ...FEATURED,
      ...ALL_BY_PRICE.filter((name) => !FEATURED.includes(name)),
    ]);
    expect(within(card('Gaming Mouse Pad XL')).getByText('$19.99')).toBeVisible();
    expect(within(card('27-inch 4K Monitor')).getByText('$349.99')).toBeVisible();
    expect(within(card('USB-C Hub 7-in-1')).getByRole('img')).toHaveAccessibleName(
      'A USB-C hub with several ports',
    );
    expect(document.querySelectorAll('main .badge')).toHaveLength(4);
  });

  it.each([
    ['Price: low to high', 'price-asc', ALL_BY_PRICE],
    [
      'Price: high to low',
      'price-desc',
      // Equal prices ($89.99) go by name in both directions.
      [
        ...ALL_BY_PRICE.slice(10).reverse(),
        'Mechanical Keyboard K200',
        'Smart Home Hub',
        ...ALL_BY_PRICE.slice(0, 8).reverse(),
      ],
    ],
    [
      'Name',
      'name',
      [
        '27-inch 4K Monitor',
        'Action Camera 4K',
        'Bluetooth Speaker Mini',
        'Fitness Tracker Band',
        'Gaming Mouse Pad XL',
        'Laptop Stand Aluminum',
        'Mechanical Keyboard K200',
        'Noise Cancelling Headphones X3',
        'Portable SSD 1TB',
        'Smart Home Hub',
        'Smartwatch Series 5',
        'USB-C Hub 7-in-1',
        'Webcam HD 1080p',
        'Wireless Charging Pad',
        'Wireless Mouse Pro',
      ],
    ],
  ])('sorts by "%s", in the address too, and keeps the focus', async (label, key, names) => {
    const { user, router } = open('/products');
    const select = await main().findByRole('combobox', { name: 'Sort by' });
    await user.selectOptions(select, label);
    expect(await cardNames('All gear')).toEqual(names);
    expect(router.state.location.search).toBe(`?sort=${key}`);
    expect(select).toHaveFocus();
    await user.selectOptions(select, 'Featured');
    expect(router.state.location.search).toBe('');
  });

  it('filters by category, keeps the order, and Back returns to the list before', async () => {
    const { user, router } = open('/products?sort=price-desc');
    const filters = within(await list('Filter by category'));
    await filters.findByRole('link', { name: 'Storage' });
    expect(filters.getAllByRole('link').map(text)).toEqual([
      'All',
      'Peripherals',
      'Accessories',
      'Audio',
      'Wearables',
      'Cameras',
      'Displays',
      'Smart Home',
      'Storage',
    ]);
    await user.click(filters.getByRole('link', { name: 'Accessories' }));
    await h1('Accessories');
    expect(router.state.location.search).toBe('?cat=Accessories&sort=price-desc');
    expect(await cardNames('Accessories')).toEqual([
      'USB-C Hub 7-in-1',
      'Laptop Stand Aluminum',
      'Wireless Charging Pad',
    ]);
    expect(main().getByRole('status')).toHaveTextContent('3 products');
    expect(filters.getByRole('link', { name: 'Accessories' })).toHaveAttribute('aria-current', 'true');
    expect(filters.getByRole('link', { name: 'All' })).not.toHaveAttribute('aria-current');
    expect(document.title).toBe('Accessories — Synthwire');

    await act(() => router.navigate(-1));
    await h1('All gear');
    expect(main().getByRole('status')).toHaveTextContent('15 products');
    expect(main().getByRole('combobox')).toHaveValue('price-desc');
  });

  it('opens on the category and order of its address; an unknown order is the usual one', async () => {
    open('/products?cat=Smart+Home&sort=price-asc');
    await h1('Smart Home');
    expect(await cardNames('Smart Home')).toEqual(['Smart Home Hub']);
    expect(main().getByRole('status')).toHaveTextContent('1 product');
    expect(main().getByRole('combobox')).toHaveValue('price-asc');
    cleanup();
    open('/products?sort=cheapest');
    await main().findByText('15 products');
    expect(main().getByRole('combobox')).toHaveValue('featured');
  });

  it('says so when the category does not exist, and leads to all products', async () => {
    const { user } = open('/products?cat=Drones');
    await h1('Category not found');
    expect(main().getByRole('status')).toHaveTextContent('No products');
    expect(main().queryByRole('article')).toBeNull();
    await user.click(main().getByRole('link', { name: 'See all gear' }));
    await main().findByText('15 products');
  });

  it('says so when the shop has no products', async () => {
    open('/products', { catalogue: without((c) => (c.products = [])) });
    await main().findByText('There are no products to show yet.');
    expect(main().queryByRole('combobox')).toBeNull();
  });
});

describe('the product page', () => {
  it('shows the product, its category, its badge and its price', async () => {
    open('/product/smartwatch-series-5');
    await h1('Smartwatch Series 5');
    expect(document.title).toBe('Smartwatch Series 5 — Synthwire');
    const crumbs = within(main().getByRole('navigation', { name: 'Breadcrumb' }));
    expect(crumbs.getByRole('link', { name: 'Home' })).toHaveAttribute('href', '/');
    expect(crumbs.getByRole('link', { name: 'Wearables' })).toHaveAttribute('href', '/products?cat=Wearables');
    const detail = document.querySelector('.detail')!;
    expect(detail).toHaveTextContent('Best seller');
    expect(detail).toHaveTextContent('$249.99');
    for (const rule of ['Free shipping from $150', 'Returns within 7 days of delivery', '2-year warranty']) {
      expect(detail).toHaveTextContent(rule);
    }
    const photo = main().getByRole('img', { name: 'A smartwatch' });
    expect(photo).toHaveAttribute('src', '/shop/products/smartwatch-series-5.jpg');
    // Its proportions are known before it arrives.
    expect(photo).toHaveAttribute('width', '1500');
    expect(photo).toHaveAttribute('height', '1000');
  });

  it('lists the related products in the order chosen by hand, without unknown ones', async () => {
    const { user } = open('/product/action-camera-4k');
    await h1('Action Camera 4K');
    expect(await cardNames('You may also like')).toEqual([
      'Portable SSD 1TB',
      'Bluetooth Speaker Mini',
      'Smartwatch Series 5',
    ]);
    await user.click(main().getByRole('link', { name: 'Portable SSD 1TB' }));
    expect(await h1('Portable SSD 1TB')).toHaveFocus();
    cleanup();

    open('/product/action-camera-4k', {
      catalogue: without((c) => {
        c.products = c.products.filter(({ productId }) => productId !== 'bluetooth-speaker-mini');
      }),
    });
    await h1('Action Camera 4K');
    expect(await cardNames('You may also like')).toEqual(['Portable SSD 1TB', 'Smartwatch Series 5']);
  });

  it('says so when the shop does not have the product', async () => {
    open('/product/aero-drone');
    await h1('Product not found');
    expect(document.title).toBe('Product not found — Synthwire');
    expect(main().queryByRole('button')).toBeNull();
    expect(main().getByRole('link', { name: 'See all gear' })).toHaveAttribute('href', '/products');
  });

  it('says so in place of a photo the server does not have', async () => {
    open('/product/smart-home-hub', {
      catalogue: without((c) => c.products.forEach((product) => (product.imageUrl = null))),
    });
    await h1('Smart Home Hub');
    expect(document.querySelector('.detail .frame')).toHaveTextContent('No photo yet');
    expect(main().queryByRole('img')).toBeNull();
  });

  // AC-5, and the page's half of AC-8.
  it.each(['en', 'pt-BR', 'es'])('has every text of all 15 products in %s', async (language) => {
    await i18n.changeLanguage(language);
    const { products } = realCatalogue(language);
    expect(products).toHaveLength(15);
    const { router } = open('/products');
    for (const product of products) {
      await act(() => router.navigate(`/product/${product.productId}`));
      await h1(product.name);
      expect(product.specs.length).toBeGreaterThan(0);
      for (const part of [
        product.categoryLabel,
        product.tagline,
        product.description,
        ...product.specs.flatMap(({ label, value }) => [label, value]),
      ]) {
        expect(part.trim()).not.toBe('');
        expect(screen.getByRole('main')).toHaveTextContent(part);
      }
      expect(product.imageAlt.trim()).not.toBe('');
      expect(main().getByRole('img', { name: product.imageAlt })).toBeVisible();
    }
  });
});

describe('the language', () => {
  it.each([
    ['pt-BR', 'Áudio', 'Mais vendido', 'Frete grátis a partir de $150', '2 produtos', 'Relógios e pulseiras'],
    ['es', 'Audio', 'Más vendido', 'Envío gratis desde $150', '2 productos', 'Relojes y pulseras'],
  ])('changes every text, in %s, but no price', async (language, audio, badge, shipping, count, wearables) => {
    open('/products?cat=Audio');
    await h1('Audio');
    await act(() => i18n.changeLanguage(language));
    await main().findByText(count);
    await h1(audio);
    expect(within(card('Noise Cancelling Headphones X3')).getByText(badge)).toBeVisible();
    expect(within(card('Noise Cancelling Headphones X3')).getByText('$199.99')).toBeVisible();
    expect(await main().findByRole('link', { name: wearables })).toHaveAttribute(
      'href',
      '/products?cat=Wearables',
    );
    cleanup();
    open('/');
    await main().findByText(shipping);
  });
});

describe.each([
  ['/', 'Hardware for the night shift.'],
  ['/products', 'All gear'],
  ['/product/usb-c-hub-7-in-1', 'USB-C Hub 7-in-1'],
])('%s while the catalogue is slow or missing', (path, heading) => {
  it('says that it is loading, with no price, photo or button that is not true yet', async () => {
    open(path, { catalogue: () => new Promise(() => {}) });
    expect(main().getAllByText(/^Loading (products|the product)…$/)[0]).toBeInTheDocument();
    expect(main().getAllByRole('heading', { level: 1 })).toHaveLength(1);
    expect(main().queryByRole('img')).toBeNull();
    expect(main().queryByRole('button')).toBeNull();
    expect(text(screen.getByRole('main'))).not.toMatch(/\$|product not found|no products/i);
  });

  it('says that it failed, and "Try again" brings the page', async () => {
    let isUp = false;
    const { user } = open(path, {
      catalogue: (language) => {
        if (!isUp) throw new TypeError('Failed to fetch');
        return realCatalogue(language);
      },
    });
    expect(await main().findByRole('alert')).toHaveTextContent('The products did not load.');
    isUp = true;
    await user.click(main().getByRole('button', { name: 'Try again' }));
    await waitFor(() => expect(main().queryByRole('alert')).toBeNull());
    await h1(heading);
    expect((await main().findAllByRole('img')).length).toBeGreaterThan(0);
    expect(screen.getByRole('main')).toHaveFocus(); // the keyboard goes on from here
  });
});

it('shows on the product page how many are in the cart, from the server', async () => {
  saveParticipantSession({ participantId: 'p-1', token: 'tok-1', displayName: 'Ada', language: 'en' });
  open('/product/usb-c-hub-7-in-1', {
    cart: [7],
    cartProduct: { productId: 'usb-c-hub-7-in-1', quantity: 3 },
  });
  await main().findByText(/3 in your cart/);
  expect(main().getByRole('link', { name: 'View cart' })).toHaveAttribute('href', '/cart');
});
