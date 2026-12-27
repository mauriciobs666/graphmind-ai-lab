// The storefront's shell in a real browser: what only layout, stylesheets and
// real focus can show. The behaviour behind it is covered by
// `src/layout/StoreLayout.test.tsx` and `src/routes.test.tsx`.
// `/shop/api/*` is answered by `./fakeShop.ts`; no server is needed beyond the
// one that serves the bundle.
import { type Page, expect as baseExpect, test } from '@playwright/test'
import { type Language, fakeShop } from './fakeShop.ts'

// Room for a busy machine; what is asserted does not depend on it.
const expect = baseExpect.configure({ timeout: 15_000 })

const PAGES = ['', 'products?cat=Audio', 'product/usb-c-hub-7-in-1', 'cart', 'order', 'profile', 'nowhere']

const isPhone = (page: Page) => page.viewportSize()!.width <= 720
const chatButton = (page: Page) => page.getByRole('button', { name: 'Chat', exact: true })
const dock = (page: Page) => page.locator('#chat-dock')

/** Goes to a page and waits until the shell has its data and its fonts. */
async function open(page: Page, path: string) {
  await page.goto(path)
  // Present in the closed phone menu too, so not `toBeVisible`.
  await expect(page.locator('#site-nav a[href*="cat=Wearables"]')).toHaveCount(1)
  await page.evaluate(() => document.fonts.ready)
}

/** How far the page, or anything in the header, sticks out of the screen. */
function sidewaysOverflow(page: Page) {
  return page.evaluate(() => {
    const width = document.documentElement.clientWidth
    const parts = [...document.querySelectorAll('.site-header :is(a, button, select)')]
      .map((part) => part.getBoundingClientRect())
      .filter((box) => box.width > 0)
    return Math.max(
      document.documentElement.scrollWidth - width,
      ...parts.map((box) => box.right - width),
      ...parts.map((box) => -box.left),
    )
  })
}

/** Header controls that lie on top of each other. */
function headerCollisions(page: Page) {
  return page.evaluate(() => {
    const parts = [...document.querySelectorAll('.site-header__inner :is(a, button, select)')]
      .map((part) => ({ text: part.getAttribute('aria-label') ?? part.textContent, box: part.getBoundingClientRect() }))
      .filter(({ box }) => box.width > 0)
    return parts.flatMap((a, i) =>
      parts
        .slice(i + 1)
        .filter(
          (b) =>
            a.box.left < b.box.right - 0.5 &&
            b.box.left < a.box.right - 0.5 &&
            a.box.top < b.box.bottom - 0.5 &&
            b.box.top < a.box.bottom - 0.5,
        )
        .map((b) => `${a.text} / ${b.text}`),
    )
  })
}

/** Every text on the page, `::before`/`::after` included, whose contrast with
 * what is behind it is under WCAG AA. Background pictures are not counted. */
function lowContrast(page: Page) {
  return page.evaluate(() => {
    const canvas = document.createElement('canvas').getContext('2d', { willReadFrequently: true })!
    const rgba = (color: string) => {
      canvas.clearRect(0, 0, 1, 1)
      canvas.fillStyle = color
      canvas.fillRect(0, 0, 1, 1)
      const [r, g, b, a] = canvas.getImageData(0, 0, 1, 1).data
      return [r, g, b, a / 255]
    }
    const over = (top: number[], under: number[]) =>
      [0, 1, 2].map((i) => top[i] * top[3] + under[i] * (1 - top[3]))
    const luminance = (color: number[]) => {
      const [r, g, b] = color.map((v) => {
        const c = v / 255
        return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4
      })
      return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }
    const backdrop = (element: Element | null): number[] => {
      if (!element) return [255, 255, 255]
      const own = rgba(getComputedStyle(element).backgroundColor)
      return own[3] === 1 ? own : over(own, backdrop(element.parentElement))
    }
    const found: string[] = []
    let checked = 0
    const check = (text: string, style: CSSStyleDeclaration, behind: number[]) => {
      checked += 1
      const [a, b] = [luminance(over(rgba(style.color), behind)), luminance(behind)]
      const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)
      const size = parseFloat(style.fontSize)
      const isLarge = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 700)
      if (ratio < (isLarge ? 3 : 4.5)) found.push(`${text}: ${ratio.toFixed(2)}`)
    }
    for (const element of document.querySelectorAll('body *')) {
      if (!element.checkVisibility()) continue
      const text = [...element.childNodes]
        .filter((node) => node.nodeType === Node.TEXT_NODE)
        .map((node) => node.textContent!.trim())
        .join('')
      if (text) check(text, getComputedStyle(element), backdrop(element))
      for (const pseudo of ['::before', '::after']) {
        const style = getComputedStyle(element, pseudo)
        if (!/^"[^"]+"/.test(style.content)) continue
        const own = rgba(style.backgroundColor)
        check(style.content, style, over(own, backdrop(element)))
      }
    }
    return { checked, found }
  })
}

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`every page fits the screen, without sideways scrolling, in ${language}`, async ({ page }) => {
    test.slow() // seven page loads
    const unexpected = await fakeShop(page, { cartQuantities: [1, 12], language })
    for (const path of PAGES) {
      await open(page, path)
      await expect(page.locator('.cart-link__count')).toHaveText('13')
      await expect(page.locator('html')).toHaveAttribute('lang', language)
      expect(await sidewaysOverflow(page), path).toBeLessThanOrEqual(0)
      expect(await headerCollisions(page), path).toEqual([])
    }
    expect(unexpected).toEqual([])
  })
}

test('the header holds together at every width between a small phone and a PC', async ({ page }) => {
  await fakeShop(page, { cartQuantities: [1, 12], language: 'pt-BR' }) // the longest menu
  await open(page, 'products')
  await expect(page.locator('.cart-link__count')).toBeVisible()
  for (const width of [1920, 1440, 1321, 1320, 1024, 768, 721, 720, 390, 381, 380, 360, 320]) {
    await page.setViewportSize({ width, height: 800 })
    expect(await sidewaysOverflow(page), `at ${width}`).toBeLessThanOrEqual(0)
    expect(await headerCollisions(page), `at ${width}`).toEqual([])
  }
})

test('the header fits when the browser is set to a larger font', async ({ page }) => {
  test.slow() // many sizes
  await fakeShop(page, { cartQuantities: [1, 12], language: 'pt-BR' })
  const browser = await page.context().newCDPSession(page)
  const widths = isPhone(page) ? [390, 360, 320] : [1920, 1600, 1440, 1321, 1024, 900, 721]
  for (const standard of [20, 24]) {
    await browser.send('Page.setFontSizes', { fontSizes: { standard, fixed: standard - 3 } })
    await open(page, 'products')
    await expect(page.locator('.cart-link__count')).toBeVisible()
    expect(await page.evaluate(() => getComputedStyle(document.documentElement).fontSize)).toBe(`${standard}px`)
    for (const width of widths) {
      await page.setViewportSize({ width, height: 900 })
      // The page hears of the new width a moment later, and moves the chat button then.
      await expect.poll(() => sidewaysOverflow(page), `${standard}px at ${width}`).toBeLessThanOrEqual(0)
      await expect.poll(() => headerCollisions(page), `${standard}px at ${width}`).toEqual([])
    }
  }
})

test('the shop has its own fonts, served with their licences', async ({ page, request }) => {
  const fonts: string[] = []
  page.on('response', (response) => {
    if (response.url().endsWith('.woff2')) fonts.push(`${response.status()} ${response.url()}`)
  })
  await fakeShop(page, { cartQuantities: [1] })
  await open(page, 'nowhere')
  await expect(page.locator('.cart-link__count')).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  // Not `document.fonts.check()`: it says yes to a font nobody has declared.
  const loaded = await page.evaluate(() =>
    [...document.fonts]
      .filter(({ status }) => status === 'loaded')
      .map(({ family, weight }) => `${family.replaceAll('"', '')} ${weight}`),
  )
  for (const font of ['Chakra Petch 700', 'Inter 400', 'JetBrains Mono 500']) expect(loaded).toContain(font)
  expect(fonts.length).toBeGreaterThan(0)
  for (const font of fonts) expect(font).toMatch(/^200 .*\/shop\/fonts\//)
  expect(
    await page.evaluate(() => getComputedStyle(document.querySelector('h1')!).fontFamily),
  ).toContain('Chakra Petch')
  for (const name of ['Chakra-Petch', 'Inter', 'JetBrains-Mono']) {
    const licence = await request.get(`fonts/OFL-${name}.txt`)
    expect(await licence.text()).toContain('SIL OPEN FONT LICENSE Version 1.1')
  }
})

test('all text has at least AA contrast', async ({ page }) => {
  test.slow() // four page loads
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await fakeShop(page, { cartQuantities: [1] })
  for (const path of ['', 'products', 'product/smartwatch-series-5', 'nowhere']) {
    await open(page, path)
    await expect(page.locator('.cart-link__count')).toBeVisible()
    if (path.startsWith('product')) await expect(page.locator('main .price').first()).toBeVisible()
    if (!isPhone(page)) await chatButton(page).click()
    const { checked, found } = await lowContrast(page)
    expect(checked).toBeGreaterThan(8)
    expect(found).toEqual([])
  }
})

test('nothing moves for a visitor who asked for reduced motion', async ({ page }) => {
  const moving = () =>
    page.evaluate(() =>
      [...document.querySelectorAll('.sw *')].filter((element) => {
        const style = getComputedStyle(element)
        return style.animationName !== 'none' || parseFloat(style.transitionDuration) > 0
      }).length,
    )
  await fakeShop(page)
  await open(page, 'nowhere')
  expect(await moving()).toBeGreaterThan(0)

  await page.emulateMedia({ reducedMotion: 'reduce' })
  await open(page, 'nowhere')
  expect(await moving()).toBe(0)
})

test('the keyboard goes through the page in reading order and never into the closed chat', async ({ page }) => {
  await fakeShop(page)
  await open(page, 'nowhere')
  const focused = () =>
    page.evaluate(() => {
      const element = document.activeElement!
      const box = element.getBoundingClientRect()
      return {
        name: element.getAttribute('aria-label') ?? element.textContent!.trim(),
        inDock: element.closest('#chat-dock') !== null,
        isOnScreen: box.width > 0 && box.top >= 0 && box.bottom <= innerHeight,
        outline: getComputedStyle(element).outlineStyle,
      }
    })
  const order: string[] = []
  for (let i = 0; i < 20; i += 1) {
    await page.keyboard.press('Tab')
    const stop = await focused()
    if (stop.name === 'Skip to content' && order.length > 0) break
    if (await page.evaluate(() => document.activeElement === document.body)) break
    expect(stop, stop.name).toMatchObject({ inDock: false, isOnScreen: true, outline: 'solid' })
    order.push(stop.name)
  }
  expect(order).toEqual(
    isPhone(page)
      ? ['Skip to content', 'Synthwire, home', 'Menu', 'Language', 'Cart, empty', 'Back to the front page', 'Chat']
      : [
          'Skip to content',
          'Synthwire, home',
          'All gear',
          'Peripherals',
          'Accessories',
          'Audio',
          'Wearables',
          'Language',
          'Chat',
          'Order',
          'Profile',
          'Cart, empty',
          'Back to the front page',
        ],
  )
})

test('the skip link passes the header', async ({ page }) => {
  await fakeShop(page)
  await open(page, 'nowhere')
  await page.keyboard.press('Tab')
  await page.keyboard.press('Enter')
  await page.keyboard.press('Tab')
  await expect(page.getByRole('link', { name: 'Back to the front page' })).toBeFocused()
})

test('the open chat stands beside the page on a PC and fills the screen on a phone', async ({ page }) => {
  await fakeShop(page, { cartQuantities: [] })
  await open(page, 'nowhere')
  await expect(dock(page)).toBeHidden()
  await chatButton(page).click()
  await expect(dock(page)).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Chat with the salesperson' })).toBeFocused()

  const [chat, main, header] = await Promise.all(
    ['#chat-dock', '#main', '.site-header'].map(async (part) => (await page.locator(part).boundingBox())!),
  )
  const { width, height } = page.viewportSize()!
  expect(await sidewaysOverflow(page)).toBeLessThanOrEqual(0)
  const link = page.getByRole('link', { name: 'Back to the front page', includeHidden: true })
  if (isPhone(page)) {
    expect(chat).toEqual({ x: 0, y: 0, width, height })
    // Nothing behind it can be reached: Tab leaves the dock only for the browser.
    for (let i = 0; i < 6; i += 1) {
      await page.keyboard.press('Tab')
      expect(
        await page.evaluate(
          () =>
            document.activeElement === document.body ||
            document.activeElement!.closest('#chat-dock') !== null,
        ),
      ).toBe(true)
    }
  } else {
    expect(chat.width).toBe(420)
    expect(chat.x + chat.width).toBe(width)
    expect(chat.y).toBeGreaterThanOrEqual(header.y + header.height - 2)
    expect(chat.y + chat.height).toBeLessThanOrEqual(height + 1)
    expect(main.x + main.width).toBeLessThanOrEqual(chat.x) // beside, not under
    await link.click()
    await expect(page.getByRole('heading', { level: 1 })).toContainText('night shift')
    await expect(dock(page)).toBeVisible()
  }

  await page.getByRole('button', { name: 'Close chat' }).click()
  await expect(dock(page)).toBeHidden()
  await expect(chatButton(page)).toBeFocused()
})

test('the phone menu opens under the header and closes after a choice', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC shows the whole menu')
  await fakeShop(page)
  await open(page, '')
  const menu = page.getByRole('navigation', { name: 'Main' })
  await expect(menu).toBeHidden()
  await page.getByRole('button', { name: 'Menu' }).click()
  await expect(menu).toBeVisible()
  expect(await sidewaysOverflow(page)).toBeLessThanOrEqual(0)
  await menu.getByRole('link', { name: 'Order' }).click()
  await expect(page).toHaveURL(/\/shop\/order$/)
  await expect(menu).toBeHidden()
})

test('every entry of the phone menu can be reached on a low screen', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC shows the whole menu')
  await page.setViewportSize({ width: 667, height: 375 }) // a phone held sideways
  await fakeShop(page)
  await open(page, '')
  await page.getByRole('button', { name: 'Menu' }).click()
  const last = page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Profile' })
  await last.scrollIntoViewIfNeeded()
  await expect(last).toBeInViewport({ ratio: 1 })
  await last.click()
  await expect(page).toHaveURL(/\/shop\/profile$/)
})

test('the page behind the phone\'s chat does not scroll', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC shows the page beside the chat')
  await fakeShop(page, { cartQuantities: [] })
  await open(page, 'products')
  await expect(page.getByRole('article')).toHaveCount(15)
  const scrollDownAt = async (y: number) => {
    await page.mouse.move(180, y)
    await page.mouse.wheel(0, 400)
    await page.waitForTimeout(500)
    return page.evaluate(() => window.scrollY)
  }
  const before = await scrollDownAt(400)
  expect(before).toBeGreaterThan(0) // the wheel works
  await chatButton(page).click()
  await expect(dock(page)).toBeVisible()
  expect(await scrollDownAt(400)).toBe(before)
  expect(await scrollDownAt(30)).toBe(before) // over the chat's heading, which has no scrolling of its own
})

test('the presenter page keeps its own look, with the name Synthwire', async ({ page }) => {
  await fakeShop(page)
  await page.goto('presenter')
  await expect(page.getByRole('banner')).toContainText('Synthwire')
  await expect(page).toHaveTitle('Presenter — Synthwire')
  expect(
    await page.evaluate(() => {
      const heading = getComputedStyle(document.querySelector('h1')!)
      return {
        hasShopFont: heading.fontFamily.includes('Chakra'),
        transform: heading.textTransform,
        root: getComputedStyle(document.documentElement).backgroundColor,
      }
    }),
  ).toEqual({ hasShopFont: false, transform: 'none', root: 'rgba(0, 0, 0, 0)' })
  // The shop's look for buttons, texts and links stays inside the shop. The one
  // paragraph is the message after a key that could not be checked.
  await page.getByRole('textbox', { name: 'Presenter key' }).fill('any')
  await page.getByRole('button', { name: 'Enter' }).click()
  await expect(page.getByRole('alert')).toBeVisible()
  for (const part of ['button', 'p', 'header a']) {
    const style = await page
      .locator(part)
      .first()
      .evaluate((element) => {
        const { textTransform, letterSpacing, fontFamily } = getComputedStyle(element)
        return { textTransform, letterSpacing, hasShopFont: /Chakra|Inter|JetBrains/.test(fontFamily) }
      })
    expect(style, part).toEqual({ textTransform: 'none', letterSpacing: 'normal', hasShopFont: false })
  }
})
