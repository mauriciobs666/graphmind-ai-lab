// Front page, product list and product page in a real browser, with the shop's
// real texts and photos: what docs/plans/cyber-storefront.md §5.2 asks for
// AC-1, AC-2, AC-5 and AC-11, and what only layout can show. The rest is in
// `src/pages/storefrontPages.test.tsx`.
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import { type Page, expect as baseExpect, test } from '@playwright/test'
import { type Language, fakeShop } from './fakeShop.ts'

// Five seconds is too short on a busy machine.
const expect = baseExpect.configure({ timeout: 15_000 })

const read = (path: string) => readFileSync(new URL(path, import.meta.url), 'utf8')

// Read here, not through `fakeShop`, so that a fault there shows.
const { products } = JSON.parse(read('../../../falkor-chat/scripts/data/catalog.json')) as {
  products: Array<{
    productId: string
    name: string
    category: string
    price: number
    text: Record<
      Language,
      {
        categoryLabel: string
        tagline: string
        description: string
        specs: Array<{ label: string; value: string }>
      }
    >
  }>
}

const main = (page: Page) => page.getByRole('main')
const heading = (page: Page, name: string) =>
  main(page).getByRole('heading', { level: 1, name, exact: true })
const cards = (page: Page) => main(page).getByRole('article')

/** Scrolls through the page until every photo has arrived. */
async function loadPhotos(page: Page) {
  for (const photo of await main(page).locator('img').all()) {
    await photo.scrollIntoViewIfNeeded()
    await expect.poll(() => photo.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBeGreaterThan(0)
  }
}

/** How far anything sticks out of the page, or a text out of its card or tile,
 * whose cut corners hide what sticks out. */
function sidewaysOverflow(page: Page) {
  return page.evaluate(() => {
    const edge = document.querySelector('main')!.getBoundingClientRect()
    return Math.max(
      document.documentElement.scrollWidth - document.documentElement.clientWidth,
      ...[...document.querySelectorAll('main :is(a, button, h1, h2, p, dd, dt, select, input, img)')]
        .map((element) => element.getBoundingClientRect())
        .filter((box) => box.width > 1)
        .map((box) => box.right - edge.right),
      ...[...document.querySelectorAll('main :is(.card, .tile, .spotlight, .empty) :is(h2, h3, p, span, dt, dd, .btn)')]
        .map((text) => {
          const range = document.createRange()
          range.selectNodeContents(text)
          const panel = text.closest('.card, .tile, .spotlight, .empty')!.getBoundingClientRect()
          return range.getBoundingClientRect().right - panel.right
        }),
    )
  })
}

test('AC-1: from the front page to the list and on to a product', async ({ page }) => {
  test.slow() // six page views
  await fakeShop(page)
  await page.goto('')
  await expect(heading(page, 'Hardware for the night shift.')).toBeVisible()
  await expect(main(page).getByRole('list', { name: 'Featured gear' }).getByRole('article')).toHaveCount(4)
  await expect(cards(page).getByText('Best seller')).toHaveCount(2)
  await expect(cards(page).getByText('New', { exact: true })).toHaveCount(2)

  await main(page).getByRole('link', { name: 'View all' }).click()
  await expect(heading(page, 'All gear')).toBeFocused()
  await expect(cards(page)).toHaveCount(15)

  await main(page).getByRole('combobox', { name: 'Sort by' }).selectOption('Price: low to high')
  await expect(page).toHaveURL(/\/shop\/products\?sort=price-asc$/)
  await expect(cards(page).first()).toContainText('Gaming Mouse Pad XL')
  await expect(cards(page).last()).toContainText('27-inch 4K Monitor')

  await main(page).getByRole('link', { name: 'Accessories', exact: true }).click()
  await expect(page).toHaveURL(/\/shop\/products\?cat=Accessories&sort=price-asc$/)
  await expect(cards(page).getByRole('heading')).toHaveText([
    'Wireless Charging Pad',
    'Laptop Stand Aluminum',
    'USB-C Hub 7-in-1',
  ])
  await page.reload()
  await expect(cards(page).getByRole('heading').first()).toHaveText('Wireless Charging Pad')
  await expect(cards(page)).toHaveCount(3)

  // The link covers the whole card: a click on the photo's place lands on it
  // (`force`, because Playwright would wait for the photo itself to be on top).
  await cards(page).last().locator('.card__media').click({ force: true })
  await expect(heading(page, 'USB-C Hub 7-in-1')).toBeFocused()
  await expect(main(page).getByRole('list', { name: 'You may also like' }).getByRole('heading')).toHaveText([
    'Laptop Stand Aluminum',
    'Portable SSD 1TB',
    '27-inch 4K Monitor',
  ])
  await page.goBack()
  await expect(cards(page)).toHaveCount(3)
})

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`AC-2: names, prices and categories are the catalogue's, in ${language}`, async ({ page }) => {
    await fakeShop(page, { language })
    await page.goto('products')
    await expect(cards(page)).toHaveCount(15)
    const shown = await cards(page).evaluateAll((articles) =>
      articles.map((article) => [
        article.querySelector('.card__title')!.textContent,
        article.querySelector('.price')!.textContent,
        article.querySelector('.eyebrow')!.textContent,
      ]),
    )
    const byName = (a: unknown[], b: unknown[]) => (String(a[0]) < String(b[0]) ? -1 : 1)
    expect(shown.sort(byName)).toEqual(
      products
        .map(({ name, price, text }) => [name, `$${price.toFixed(2)}`, text[language].categoryLabel])
        .sort(byName),
    )
  })

  test(`AC-5: every product page has its texts, and fits the screen, in ${language}`, async ({ page }) => {
    test.slow() // sixteen pages
    await page.emulateMedia({ reducedMotion: 'reduce' })
    await fakeShop(page, { language })
    await page.goto('products')
    for (const { productId, name, text } of products) {
      await page.locator(`main a[href$="/product/${productId}"]`).click()
      await expect(heading(page, name)).toBeVisible()
      const { tagline, description, specs } = text[language]
      expect(specs.length).toBeGreaterThan(0)
      await expect(main(page).getByText(tagline, { exact: true })).toBeVisible()
      await expect(main(page).getByText(description, { exact: true })).toBeVisible()
      await expect(main(page).locator('.specs > div')).toHaveText(
        specs.map(({ label, value }) => `${label}${value}`),
      )
      expect(await sidewaysOverflow(page), name).toBeLessThanOrEqual(0)
      await page.goBack()
      await expect(cards(page)).toHaveCount(15)
    }
  })
}

test('AC-11: all 15 products show their own 3:2 photo, whole, from a listed source', async ({ page }) => {
  test.slow() // fifteen photos
  await fakeShop(page)
  await page.goto('products')
  await expect(cards(page)).toHaveCount(15)
  await loadPhotos(page)
  const photos = await cards(page)
    .locator('img')
    .evaluateAll((images) =>
      (images as HTMLImageElement[]).map((img) => {
        const frame = img.closest('.frame')!
        return {
          file: new URL(img.src).pathname.split('/').at(-1)!,
          alt: img.alt,
          natural: img.naturalWidth / img.naturalHeight,
          frame: frame.clientWidth / frame.clientHeight,
          fit: getComputedStyle(img).objectFit,
        }
      }),
    )
  expect(photos.map(({ file }) => file).sort()).toEqual(products.map(({ productId }) => `${productId}.jpg`).sort())
  const sources = read('../../PHOTO_SOURCES.md')
  for (const { file, alt, natural, frame, fit } of photos) {
    expect(alt, file).not.toBe('')
    expect(natural, file).toBeCloseTo(1.5, 2)
    expect(frame, file).toBeCloseTo(1.5, 1)
    expect(fit, file).toBe('cover')
    expect(sources, file).toMatch(new RegExp(`^\\| \`${file.replace('.', '\\.')}\` \\| <https://.+> \\|`, 'm'))
  }
  expect(readdirSync(new URL('../../public/products/', import.meta.url))).toHaveLength(15)
})

test('nothing jumps when the catalogue and the photos arrive late', async ({ page }) => {
  test.slow() // slowed down on purpose
  await page.emulateMedia({ reducedMotion: 'reduce' }) // the pages rise 10 px as they open
  await fakeShop(page)
  await page.route('**/shop/products/*.jpg', async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 700))
    await route.continue()
  })
  let answer = () => {}
  let held = Promise.resolve()
  await page.route('**/shop/api/catalog?*', async (route) => {
    await held
    await route.fallback()
  })
  await page.addInitScript(() => {
    Object.assign(window, { shifts: 0 })
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries() as Array<PerformanceEntry & { value: number }>) {
        Object.assign(window, { shifts: (window as unknown as { shifts: number }).shifts + entry.value })
      }
    }).observe({ type: 'layout-shift', buffered: true })
  })
  for (const path of ['', 'products', 'products?cat=Audio', 'product/action-camera-4k']) {
    held = new Promise((resolve) => (answer = resolve))
    await page.goto(path)
    await expect(main(page).getByText(/^Loading/).first()).toBeAttached()
    // The empty shapes have the photos' proportions.
    const shape = (await main(page).locator('.frame').first().boundingBox())!
    expect(shape.width / shape.height, path).toBeCloseTo(1.5, 1)
    await page.evaluate(() => document.fonts.ready)
    answer()
    await expect(main(page).locator('img').first()).toBeVisible()
    await expect
      .poll(() => main(page).locator('img').first().evaluate((img: HTMLImageElement) => img.naturalWidth))
      .toBeGreaterThan(0)
    // The measure below leaves out what is replaced, as the empty shapes are.
    const photo = (await main(page).locator('.frame').first().boundingBox())!
    expect(Math.abs(photo.y - shape.y), path).toBeLessThan(10)
    // 0.1 is the limit for "good" in Core Web Vitals. The front page's opening
    // text has some of it on a phone; a category's short list, the footer on a PC.
    const limit = path === '' ? 0.1 : page.viewportSize()!.width <= 720 ? 0.01 : 0.05
    expect(await page.evaluate(() => (window as unknown as { shifts: number }).shifts), path).toBeLessThan(limit)
  }
})

test('the pages fit beside the open chat and on the narrowest phone, in Portuguese', async ({ page }) => {
  test.slow() // three page views
  await fakeShop(page, { language: 'pt-BR' })
  const isPhone = page.viewportSize()!.width <= 720
  // 721 px is the narrowest screen that still has the chat beside the page.
  await page.setViewportSize({ width: isPhone ? 320 : 721, height: 900 })
  for (const path of ['', 'products', 'product/noise-cancelling-headphones-x3']) {
    await page.goto(path)
    await expect(main(page).locator('img').first()).toBeVisible()
    if (!isPhone) await page.getByRole('button', { name: 'Chat', exact: true }).click()
    expect(await sidewaysOverflow(page), path).toBeLessThanOrEqual(0)
  }
})

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`the pages fit a phone whose browser is set to a larger font, in ${language}`, async ({ page }) => {
    const own = page.viewportSize()!.width
    test.skip(own > 720, 'phone widths')
    test.slow() // many sizes
    await fakeShop(page, { language })
    const browser = await page.context().newCDPSession(page)
    for (const standard of [20, 24]) {
      await browser.send('Page.setFontSizes', { fontSizes: { standard, fixed: standard - 3 } })
      for (const path of ['', 'products', 'product/action-camera-4k', 'product/smartwatch-series-5']) {
        await page.goto(path)
        await expect(main(page).locator('img').first()).toBeVisible()
        await page.evaluate(() => document.fonts.ready)
        for (const width of own === 360 ? [360, 320] : [own]) {
          await page.setViewportSize({ width, height: 900 })
          expect(await sidewaysOverflow(page), `${path} ${standard}px at ${width}`).toBeLessThanOrEqual(0)
        }
      }
    }
  })
}

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`name and count of a category stay inside its tile, also longer ones, in ${language}`, async ({ page }) => {
    await fakeShop(page, { language })
    await page.goto('')
    await expect(main(page).locator('a.tile')).toHaveCount(8)
    await page.evaluate(() => document.fonts.ready)
    /** The least room between a text and the edge of its tile, beyond the padding. */
    const room = () =>
      main(page).locator('a.tile').evaluateAll((tiles) =>
        Math.min(
          ...tiles.flatMap((tile) => {
            const body = tile.querySelector('.tile__body')!
            const { right } = body.getBoundingClientRect()
            const padding = parseFloat(getComputedStyle(body).paddingRight)
            return [...body.querySelectorAll('span')].map((text) => {
              const range = document.createRange()
              range.selectNodeContents(text)
              return right - padding - range.getBoundingClientRect().right
            })
          }),
        ),
      )
    const own = page.viewportSize()!.width
    const widths = own > 720 ? [1440, 1280] : [own]
    for (const width of widths) {
      await page.setViewportSize({ width, height: 900 })
      expect(await room(), `at ${width}`).toBeGreaterThan(-0.5)
    }
    const names = main(page).locator('.tile__name')
    if (own > 720) {
      // The count gives way before the name is broken.
      const lines = await names.evaluateAll((all) =>
        all.map((name) => name.getBoundingClientRect().height / parseFloat(getComputedStyle(name).lineHeight)),
      )
      expect(Math.max(...lines)).toBeLessThan(1.5)
    }
    for (const name of ['Almacenamientos', 'Almacenamiento externo', 'Elektrizitätsversorgungsgeräte']) {
      await names.evaluateAll((all, text) => all.forEach((one) => (one.textContent = text)), name)
      for (const width of widths) {
        await page.setViewportSize({ width, height: 900 })
        expect(await room(), `${name} at ${width}`).toBeGreaterThan(-0.5)
      }
    }
  })
}

test('a filter changes the list without moving the page or the focus', async ({ page }) => {
  await fakeShop(page)
  await page.setViewportSize({ width: page.viewportSize()!.width, height: 700 }) // four products are higher
  await page.goto('products')
  const filter = main(page).getByRole('link', { name: 'Peripherals', exact: true })
  await filter.scrollIntoViewIfNeeded()
  await page.evaluate(() => window.scrollTo(0, 60))
  await filter.click()
  await expect(cards(page)).toHaveCount(4)
  await expect(filter).toBeFocused()
  await page.waitForTimeout(200)
  expect(await page.evaluate(() => window.scrollY)).toBe(60)
})

test('a new page starts at the top, and Back returns to the old place', async ({ page }) => {
  await fakeShop(page)
  await page.goto('products')
  const last = cards(page).last().getByRole('link')
  await last.scrollIntoViewIfNeeded()
  const place = await page.evaluate(() => window.scrollY)
  expect(place).toBeGreaterThan(300)
  await last.click()
  await expect(heading(page, '27-inch 4K Monitor')).toBeVisible()
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(0)
  await page.goBack()
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(place - 50)
})

test('the document has the shop\'s icon and a description', async ({ page, request }) => {
  await fakeShop(page)
  await page.goto('')
  await expect(page.locator('meta[name="description"]')).toHaveAttribute('content', /Synthwire/)
  const icon = await request.get(new URL((await page.locator('link[rel="icon"]').getAttribute('href'))!, page.url()).href)
  expect(icon.headers()['content-type']).toContain('image/svg+xml')
  expect(await icon.text()).toContain('#19e3ff')
  expect(existsSync(new URL('../../public/favicon.svg', import.meta.url))).toBe(true)
})
