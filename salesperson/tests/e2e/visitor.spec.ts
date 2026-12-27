// Giving a name, changing the language and adding to the cart, as far as only a
// real browser shows it: where the focus goes, what can be reached and seen, two
// tabs, no connection. The rules are covered by `src/visitor/visitor.test.tsx`,
// `src/layout/LanguageMenu.test.tsx` and `src/cart/clickQueue.test.ts`.
import { type Page, expect as baseExpect, test } from '@playwright/test'
import { FakeShop, type Language, fakeCatalogue, serveShop } from './fakeShop.ts'

const expect = baseExpect.configure({ timeout: 15_000 })

const HUB = 'product/usb-c-hub-7-in-1'

const newShop = () => new FakeShop((language) => fakeCatalogue(language as Language))
const isPhone = (page: Page) => page.viewportSize()!.width <= 720
const dialog = (page: Page) => page.getByRole('dialog', { name: 'What is your name?' })
const nameField = (page: Page) => page.getByRole('textbox', { name: 'Your name' })
const addButton = (page: Page) => page.getByRole('button', { name: 'Add to cart' })
const languageMenu = (page: Page) => page.getByRole('banner').getByRole('combobox')

/** Parts of `selector` that stick out of the screen. */
const outside = (page: Page, selector: string) =>
  page.locator(selector).evaluateAll((parts) =>
    parts
      .map((part) => ({ part: part.className || part.tagName, box: part.getBoundingClientRect() }))
      .filter(({ box }) => box.left < 0 || box.top < 0 || box.right > innerWidth || box.bottom > innerHeight)
      .map(({ part }) => part),
  )

test('the name dialog holds the focus, fits the screen, and gives the focus back', async ({ page }) => {
  await serveShop(page, newShop())
  await page.goto(HUB)
  await addButton(page).click()
  await expect(nameField(page)).toBeFocused()
  expect(await outside(page, '.name-dialog, .name-dialog *')).toEqual([])
  // Below 16px a phone enlarges the page when the field is chosen.
  expect(await nameField(page).evaluate((field) => parseFloat(getComputedStyle(field).fontSize))).toBeGreaterThanOrEqual(16)

  const stops = new Set<string>()
  for (let i = 0; i < 8; i += 1) {
    await page.keyboard.press('Tab')
    stops.add(
      await page.evaluate(() => {
        const element = document.activeElement!
        if (element === document.body) return 'browser'
        return element.closest('dialog') ? element.textContent || 'field' : 'page behind'
      }),
    )
  }
  expect([...stops].filter((stop) => stop !== 'browser').sort()).toEqual(['Continue', 'Not now', 'field'])

  await page.keyboard.press('Escape')
  await expect(dialog(page)).toHaveCount(0)
  await expect(addButton(page)).toBeFocused()

  await page.keyboard.press('Enter')
  await nameField(page).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  await expect(addButton(page)).toBeFocused()
})

test('the name dialog can be used on a phone held sideways', async ({ page }) => {
  await page.setViewportSize({ width: 568, height: 260 })
  await serveShop(page, newShop())
  await page.goto(HUB)
  await addButton(page).click()
  await expect(dialog(page)).toBeInViewport({ ratio: 1 })
  await dialog(page).getByRole('button', { name: 'Not now' }).click()
  await expect(dialog(page)).toHaveCount(0)
})

test('a name given for the chat opens it, with the focus on its heading', async ({ page }) => {
  await serveShop(page, newShop())
  await page.goto('products')
  await page.getByRole('button', { name: 'Chat', exact: true }).click()
  await nameField(page).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.locator('#chat-dock')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Chat with the salesperson' })).toBeFocused()
})

test('without a connection the dialog says so, and finishes once it is back', async ({ page, context }) => {
  let isOffline = false
  await serveShop(page, newShop(), async (route) => {
    if (!isOffline) return false
    await route.abort('internetdisconnected')
    return true
  })
  await page.goto(HUB)
  await expect(addButton(page)).toBeVisible()
  isOffline = true
  await context.setOffline(true)
  await addButton(page).click()
  await nameField(page).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(dialog(page).getByRole('alert')).toContainText('could not reach the shop')
  expect(await outside(page, '.name-dialog, .name-dialog *')).toEqual([])
  isOffline = false
  await context.setOffline(false)
  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.getByText('1 in your cart.')).toBeVisible()
})

test('two tabs are one visitor, with one cart and one language', async ({ page, context }) => {
  const shop = newShop()
  const other = await context.newPage()
  for (const tab of [page, other]) {
    await serveShop(tab, shop)
    await tab.goto(HUB)
    await addButton(tab).click()
    await expect(dialog(tab)).toBeVisible()
  }
  await nameField(page).fill('Ada')
  await nameField(page).press('Enter')
  // The other tab's click goes on by itself.
  await expect(dialog(other)).toHaveCount(0)
  await expect(page.getByText('2 in your cart.')).toBeVisible()
  await expect(other.getByText('2 in your cart.')).toBeVisible()
  expect(shop.visitors).toHaveLength(1)

  await languageMenu(other).selectOption('es')
  await expect(page.getByText('2 en tu carrito.')).toBeVisible()

  shop.resetEveryone()
  for (const tab of [page, other]) {
    await expect(tab).toHaveURL(/\/shop\/?$/)
    await expect(tab.locator('html')).toHaveAttribute('lang', 'en')
  }
})

test('an unconfirmed click that a later one overtakes can no longer be repeated', async ({ page }) => {
  test.slow() // the thirty seconds of repeats, for real
  const shop = newShop()
  const opIds = new Set<string>()
  await serveShop(page, shop, async (route, request) => {
    const click = request.body as { productId?: string; opId: string } | null
    if (request.path !== '/shop/api/cart' || click?.productId !== 'usb-c-hub-7-in-1') return false
    opIds.add(click.opId)
    await route.fulfill({ status: 503, json: { error: 'dependency_unavailable' } })
    return true
  })
  await page.goto(HUB)
  await addButton(page).click()
  await nameField(page).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('button', { name: 'Adding…' })).toBeVisible()
  await expect(page.getByRole('button', { name: 'Try again' })).toBeVisible({ timeout: 40_000 })
  expect(opIds.size).toBe(1)

  // Another product, without a new page load.
  await page.locator('main').getByRole('article').getByRole('link').first().click()
  await expect(page).not.toHaveURL(/usb-c-hub/)
  await addButton(page).click()
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  await page.goBack()
  await expect(page.getByText('Check the quantity of USB-C Hub 7-in-1.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Try again' })).toHaveCount(0)
})

// A keyboard takes about 290 pixels. Some browsers make the page lower with it, the
// others only what is seen of the page (`visualViewport`).
for (const isPageLower of [true, false]) {
  test(`a typed quantity that is corrected says so above the phone's keyboard, ${isPageLower ? 'page lowered' : 'page covered'}`, async ({ page }) => {
    test.skip(!isPhone(page), 'a PC has no keyboard on its screen')
    await serveShop(page, newShop())
    if (!isPageLower) {
      await page.addInitScript(() => {
        const full = Object.getOwnPropertyDescriptor(VisualViewport.prototype, 'height')!.get!
        Object.defineProperty(VisualViewport.prototype, 'height', {
          get() {
            const isTyping = document.activeElement?.tagName === 'INPUT'
            return full.call(this) - (isTyping ? 290 : 0)
          },
        })
      })
    }
    for (const [width, height] of [[320, 568], [360, 740]]) {
      for (const [language, add] of [
        ['en', 'Add to cart'],
        ['es', 'Agregar al carrito'],
        ['pt-BR', 'Adicionar ao carrinho'],
      ]) {
        const screen = `${width}x${height} ${language}`
        await page.setViewportSize({ width, height })
        await page.goto(HUB)
        await languageMenu(page).selectOption(language)
        const button = page.getByRole('button', { name: add, exact: true })
        const field = page.getByRole('spinbutton')
        await field.fill('50')
        const seen = height - 290
        if (isPageLower) await page.setViewportSize({ width, height: seen })
        // As a visitor would have it: the button just above the keyboard.
        await button.evaluate((element, bottom) => {
          window.scrollBy(0, element.getBoundingClientRect().bottom + 4 - bottom)
        }, seen)
        const scrolled = () => page.evaluate(() => window.scrollY)
        const before = await scrolled()
        const target = (await button.boundingBox())!
        await page.touchscreen.tap(target.x + target.width / 2, target.y + target.height / 2)
        const note = page.locator('.note p').first()
        await expect(note).toContainText('20')
        await expect(field).toBeFocused()

        // Along both edges of each: itself, not the header, the chat button or the keyboard.
        const covered = await page.evaluate((bottom) => {
          const parts = { field: '#quantity', button: '.buy [type=submit]', note: '.note p' }
          return Object.entries(parts).flatMap(([name, selector]) => {
            const part = document.querySelector(selector)!
            const box = part.getBoundingClientRect()
            const rows = [0, 0.25, 0.5, 0.75, 1].map((at) => box.top + 2 + at * (box.height - 4))
            const points = rows.flatMap((y) => [
              [box.left + 4, y],
              [box.right - 4, y],
            ])
            const isSeen = points.every(
              ([x, y]) => y < bottom && part.contains(document.elementFromPoint(x, y)),
            )
            return isSeen ? [] : [name]
          })
        }, seen)
        expect(covered, screen).toEqual([])

        // No further than the note needs, and not again.
        const noteHeight = (await note.boundingBox())!.height
        const moved = (await scrolled()) - before
        expect(moved, screen).toBeGreaterThan(0)
        expect(moved, screen).toBeLessThanOrEqual(noteHeight + 24)
        await page.waitForTimeout(300)
        expect((await scrolled()) - before, screen).toBe(moved)
      }
    }
  })
}

test('the note about a corrected quantity leaves the page still where there is room', async ({ page }) => {
  await serveShop(page, newShop())
  await page.goto(HUB)
  const field = page.getByRole('spinbutton')
  await field.fill('50')
  await field.evaluate((element) => element.scrollIntoView({ block: 'center' }))
  const before = await page.evaluate(() => window.scrollY)
  await page.keyboard.press('Enter')
  await expect(page.getByText('The quantity is now 20', { exact: false })).toBeInViewport({ ratio: 1 })
  expect(await page.evaluate(() => window.scrollY)).toBe(before)
})

test('the language menu is in reach on every screen, and its message fits', async ({ page }) => {
  const shop = newShop()
  let isDown = true
  await serveShop(page, shop, async (route, request) => {
    if (!isDown || request.method !== 'PUT') return false
    await route.fulfill({ status: 503, json: { error: 'dependency_unavailable' } })
    return true
  })
  await page.goto(HUB)
  const box = (await languageMenu(page).boundingBox())!
  expect(box.height).toBeGreaterThanOrEqual(42)
  expect(box.width).toBeGreaterThanOrEqual(42)
  // The invisible menu, not something above it, takes the click.
  expect(
    await page.evaluate(
      ({ x, y, width, height }) => document.elementFromPoint(x + width / 2, y + height / 2)?.tagName,
      box,
    ),
  ).toBe('SELECT')

  await addButton(page).click()
  await nameField(page).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  await languageMenu(page).selectOption('es')
  await expect(page.getByText('The language could not be changed.')).toBeVisible()
  await page.getByRole('button', { name: 'Close message' }).press('Enter')
  await expect(languageMenu(page)).toBeFocused()
  await languageMenu(page).selectOption('es')
  await expect(page.getByText('The language could not be changed.')).toBeVisible()
  if (isPhone(page)) {
    for (const width of [page.viewportSize()!.width, 320]) {
      await page.setViewportSize({ width, height: 740 })
      expect(await outside(page, '.lang__note, .lang__note *')).toEqual([])
    }
  } else {
    expect(await outside(page, '.lang__note, .lang__note *')).toEqual([])
  }
  isDown = false
  await page.locator('.lang__note').getByRole('button', { name: 'Try again' }).press('Enter')
  await expect(languageMenu(page)).toBeFocused()
  await expect(page.getByText('1 en tu carrito.')).toBeVisible()
  await expect(page.locator('.lang__note')).toHaveCount(0)
})
