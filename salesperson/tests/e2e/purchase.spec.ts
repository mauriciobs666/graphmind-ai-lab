// From the cart to an order and to the reset, in a real browser: what only layout, real
// focus and the phone's Back button can show, and AC-4, AC-9 and AC-13 as a visitor goes
// through them. The rules behind it are in the unit tests of `src/pages`, `src/checkout`
// and `src/cart`; the same against a real server is in `live-shop.spec.ts`.
import { type Page, expect as baseExpect, test } from '@playwright/test'
import { FakeShop, type Language, fakeCatalogue, serveShop } from './fakeShop.ts'

const expect = baseExpect.configure({ timeout: 15_000 })

const MOUSE = 'wireless-mouse-pro'
/** The longest name, and a price with four digits before the point when there are many. */
const HEADPHONES = 'noise-cancelling-headphones-x3'
const ADDRESS = 'Rua das Flores, 120, Curitiba, PR, 80010-000'
const TEXTS = {
  en: { checkout: 'Checkout', cart: 'Your cart:', ask: 'Shall I place this order?', close: 'Close chat' },
  'pt-BR': { checkout: 'Finalizar compra', cart: 'Seu carrinho:', ask: 'Posso finalizar este pedido?', close: 'Fechar chat' },
  es: { checkout: 'Finalizar compra', cart: 'Tu carrito:', ask: '¿Confirmo este pedido?', close: 'Cerrar chat' },
}

const LONG_NUMBER = '0c4f6d1e8b2a4d7f9e3b5a6c7d8e9f01'
const isPhone = (page: Page) => page.viewportSize()!.width <= 720
const log = (page: Page) => page.getByRole('log')
const dock = (page: Page) => page.locator('#chat-dock')
const status = (page: Page) => page.locator('.status')

/** What the page asks the shop to do with an order, from now on. */
function changesOf(page: Page) {
  const sent: unknown[] = []
  page.on('request', (request) => {
    if (request.url().endsWith('/order/advance')) sent.push(request.postDataJSON())
  })
  return sent
}

/** Opens the question of "Cancel order", for an order with a number as long as a real one. */
async function askToCancel(page: Page) {
  await page.locator('main .summary .btn').click()
  await expect(page.locator('.question')).toContainText(LONG_NUMBER)
}

/** A visitor with an address and `cart`. */
async function visit(page: Page, cart: Record<string, number>, language: Language = 'en') {
  const shop = new FakeShop((asked) => fakeCatalogue(asked as Language))
  shop.hasAgent = true
  const visitor = shop.join('Ada', language)
  visitor.address = ADDRESS
  for (const [productId, quantity] of Object.entries(cart)) visitor.cart.set(productId, quantity)
  await serveShop(page, shop)
  const { participantId, token, displayName } = visitor
  await page.addInitScript((session) => {
    localStorage.setItem('salesperson.participant', JSON.stringify(session))
    localStorage.setItem('salesperson.language', JSON.stringify(session.language))
  }, { participantId, token, displayName, language })
  return { shop, visitor }
}

test('AC-4: what the chat puts into the cart can be changed and removed by clicking', async ({ page }) => {
  const { visitor } = await visit(page, { [MOUSE]: 1 })
  await page.goto('cart')
  await expect(page.locator('.line')).toHaveCount(1)
  visitor.cart.set(HEADPHONES, 2) // the agent
  await expect(page.locator('.line')).toHaveCount(2)
  const name = 'Noise Cancelling Headphones X3'
  await page.getByRole('button', { name: `Decrease quantity of ${name}` }).click()
  await expect(page.getByRole('status', { name: `Quantity of ${name}` })).toHaveText('1')
  await page.getByRole('button', { name: `Remove ${name}` }).click()
  await expect(page.getByText(`${name} is no longer in your cart.`)).toBeVisible()
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  expect([...visitor.cart]).toEqual([[MOUSE, 1]])
})

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`AC-13: checkout, from the keyboard, in ${language}`, async ({ page }) => {
    const { shop, visitor } = await visit(page, { [MOUSE]: 2 }, language)
    const text = TEXTS[language]
    await page.goto('products')
    await page.locator('.cart-link').click()
    await page.getByRole('button', { name: text.checkout }).focus()
    await page.keyboard.press('Enter')
    await expect(dock(page)).toBeVisible()
    await expect(dock(page).getByRole('heading')).toBeFocused()
    const message = log(page).getByRole('listitem')
    await expect(message).toHaveCount(1)
    await expect(message).toContainText(text.cart)
    await expect(message).toContainText('2 × Wireless Mouse Pro: $59.98')
    await expect(message).toContainText(text.ask)
    await expect(message).toBeInViewport({ ratio: 1 })
    expect(visitor.order).toBeNull()

    // Until the visitor's first message the language can be changed.
    if (isPhone(page)) await page.getByRole('button', { name: text.close }).click()
    const other = language === 'es' ? 'en' : 'es'
    await page.getByRole('banner').getByRole('combobox').selectOption(other)
    await expect(page.getByRole('button', { name: TEXTS[other].checkout })).toBeVisible()
    if (isPhone(page)) await page.getByRole('button', { name: 'Chat', exact: true }).click()
    await expect(message).toContainText(TEXTS[other].ask)

    await dock(page).getByRole('textbox').fill('ok')
    await page.keyboard.press('Enter')
    await expect(message).toHaveCount(2)
    shop.placeOrder(visitor)
    shop.reply(visitor, 'Done.')
    await expect(message).toHaveCount(3)
    // The page behind follows.
    if (isPhone(page)) await page.goBack()
    await expect(page).toHaveURL(/\/shop\/cart$/)
    await expect(page.locator('.line')).toHaveCount(0)
    await expect(page.locator('.cart-link__count')).toHaveCount(0)
    // And says where the products went.
    await page.getByRole('main').locator('a[href="/shop/order"]').click()
    await expect(page.locator('.facts__code')).toHaveText(visitor.order!.orderId)
  })
}

test('AC-9: shipped, delivered, and a reset without loading the page again', async ({ page }) => {
  const { shop, visitor } = await visit(page, { [MOUSE]: 2, [HEADPHONES]: 1 })
  shop.placeOrder(visitor)
  shop.say(visitor, 'user', 'yes')
  await page.goto('order')
  await page.evaluate(() => Object.assign(window, { isSamePage: true }))
  await expect(status(page)).toHaveText('Placed')
  await expect(page.locator('.line')).toHaveCount(2)
  await expect(page.getByRole('main')).not.toContainText(ADDRESS)
  await page.getByRole('button', { name: 'Mark as shipped' }).click()
  await expect(status(page)).toHaveText('Shipped')
  await page.getByRole('button', { name: 'Mark as delivered' }).click()
  await expect(status(page)).toHaveText('Delivered')

  await page.locator('a[href="/shop/profile"]').first().evaluate((link: HTMLElement) => link.click())
  await expect(page.getByText(ADDRESS)).toBeVisible()
  await page.getByRole('button', { name: 'Reset my session' }).press('Enter')
  await expect(page.getByText('Reset now? This cannot be undone.')).toBeFocused()
  await expect(page.getByRole('button', { name: 'Yes, reset' })).toBeEnabled()
  await page.keyboard.press('Tab')
  await expect(page.getByRole('button', { name: 'Yes, reset' })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page.getByText(/Your session was reset/)).toBeVisible()
  await expect(page.getByRole('button', { name: 'Reset my session' })).toBeFocused()
  await expect(page.getByText(ADDRESS)).toHaveCount(0)
  await expect(page).toHaveURL(/\/shop\/profile$/)
  await page.locator('a[href="/shop/order"]').first().evaluate((link: HTMLElement) => link.click())
  await expect(page.getByText('You have no order yet.')).toBeVisible()
  expect(await page.evaluate(() => 'isSamePage' in window)).toBe(true)
  expect(shop.unexpected).toEqual([])
})

test('AC-9: an order can be cancelled after a question, and names no address that was given after it', async ({ page }) => {
  const { shop, visitor } = await visit(page, { [MOUSE]: 1 })
  shop.placeOrder(visitor)
  visitor.address = '9 Oak Avenue, Springfield, IL 62704' // told to the agent after the order
  await page.goto('order')
  await expect(page.locator('.facts')).toBeVisible()
  await expect(page.getByRole('main')).not.toContainText('Oak Avenue')
  const sent = changesOf(page)
  const start = page.getByRole('button', { name: 'Cancel order' })
  const total = await page.locator('.sum__total dd').textContent()
  const question = page.getByText(`Cancel order ${visitor.order!.orderId} for ${total}? This cannot be undone.`)
  const no = page.getByRole('button', { name: 'No, keep the order' })
  const yes = page.getByRole('button', { name: 'Yes, cancel the order' })

  // The keyboard: into the question, to "no" first, and back to where it began.
  await start.press('Enter')
  await expect(question).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(no).toBeFocused()
  await page.keyboard.press('Tab')
  await expect(yes).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(question).toHaveCount(0)
  await expect(start).toBeFocused()
  await start.press('Enter')
  await page.keyboard.press('Tab')
  await expect(no).toBeEnabled()
  await page.keyboard.press('Enter')
  await expect(question).toHaveCount(0)
  await expect(start).toBeFocused()
  // A double click answers nothing.
  await start.dblclick()
  await expect(question).toBeVisible()
  // Leaving is no answer either.
  await page.locator('a[href="/shop/cart"]').first().evaluate((link: HTMLElement) => link.click())
  await expect(page.getByRole('heading', { level: 1, name: 'Your cart' })).toBeVisible()
  await page.goBack()
  await expect(start).toBeVisible()
  await expect(question).toHaveCount(0)
  expect(sent).toEqual([])
  expect(visitor.order!.status).toBe('placed')

  await start.click()
  await expect(yes).toBeEnabled()
  await yes.press('Enter')
  await expect(status(page)).toHaveText('Cancelled')
  expect(sent).toEqual([{ orderId: visitor.order!.orderId, transition: 'cancel' }])
  await expect(page.getByRole('button', { name: 'Cancel order' })).toHaveCount(0)
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
})

test('AC-9: "Cancel order" means the order on the page, not one placed a moment ago', async ({ page }) => {
  const { shop, visitor } = await visit(page, { [MOUSE]: 1 })
  const first = shop.placeOrder(visitor)
  const sent = changesOf(page)
  // The page does not read of the second order before the click.
  let lastRead: string | undefined
  let isHeld = false
  await page.route('**/shop/api/order/advance', (route) => {
    isHeld = false
    return route.fallback()
  })
  await page.route('**/shop/api/state', (route) => {
    if (!isHeld) return route.fallback()
    return route.fulfill({ status: 200, contentType: 'application/json', body: lastRead })
  })
  page.on('response', async (response) => {
    if (!isHeld && response.url().endsWith('/state')) lastRead = await response.text()
  })
  await page.goto('order')
  await expect(page.locator('.facts__code')).toHaveText(first.orderId)
  await expect.poll(() => lastRead).toContain(first.orderId)
  await page.getByRole('button', { name: 'Cancel order' }).click()
  isHeld = true
  visitor.cart.set(HEADPHONES, 3)
  const second = shop.placeOrder(visitor)
  expect(second.orderId).not.toBe(first.orderId)
  await page.getByRole('button', { name: 'Yes, cancel the order' }).click()

  await expect(page.getByText('A newer order had already been placed, so nothing was changed.')).toBeInViewport()
  await expect(page.locator('.facts__code')).toHaveText(second.orderId)
  await expect(status(page)).toHaveText('Placed')
  await expect(page.getByRole('heading', { level: 1 })).toBeFocused()
  expect(sent).toEqual([{ orderId: first.orderId, transition: 'cancel' }])
  expect([first.status, visitor.order!.status]).toEqual(['placed', 'placed'])
  // From now on the button is about the order that is shown.
  await page.getByRole('button', { name: 'Cancel order' }).click()
  await expect(page.getByText(`Cancel order ${second.orderId} for `)).toBeFocused()
})

/** Opens the page with the button at the foot of the screen, or in its middle, and gives
 * the point of a press on it. */
async function openAt(
  page: Page,
  { path, name, isTooLow, aboveFoot = 0 }: { path: string; name: string; isTooLow: boolean; aboveFoot?: number },
) {
  const { shop, visitor } = await visit(page, { [MOUSE]: 1 })
  shop.placeOrder(visitor).orderId = LONG_NUMBER
  const sent: string[] = []
  page.on('request', (request) => {
    if (/advance|reset/.test(request.url())) sent.push(request.url())
  })
  // The profile fits a PC's screen; a lower one has a foot too.
  if (isTooLow && !isPhone(page)) await page.setViewportSize({ width: 1440, height: path === 'order' ? 600 : 420 })
  await page.goto(path)
  const start = page.getByRole('button', { name })
  await expect(start).toBeVisible()
  await page.evaluate(() => document.fonts.ready)
  await start.evaluate((button, [isTooLow, aboveFoot]) => {
    const { top, bottom } = button.getBoundingClientRect()
    scrollBy({ top: isTooLow ? bottom - innerHeight + 4 + aboveFoot : top - innerHeight / 2, behavior: 'instant' })
  }, [isTooLow, aboveFoot] as const)
  const { x, y, width, height } = (await start.boundingBox())!
  return { sent, start, press: { x: x + width * 0.3, y: y + height / 2 } }
}

const QUESTIONS = [
  { path: 'order', name: 'Cancel order', isTooLow: true },
  { path: 'profile', name: 'Reset my session', isTooLow: true },
  { path: 'order', name: 'Cancel order', isTooLow: false },
]
for (const { path, name, isTooLow } of QUESTIONS) {
  const place = isTooLow ? 'at the foot of the screen' : 'in the middle of the screen'
  const open = (page: Page) => openAt(page, { path, name, isTooLow })
  const answers = (page: Page) => page.locator('.question .btn')

  test(`"${name}" ${place}: one press shows the question and both answers`, async ({ page }) => {
    const { press } = await open(page)
    await page.mouse.click(press.x, press.y)
    await expect(answers(page).first()).toBeVisible()
    const atFirst = await page.evaluate(() => scrollY)
    await expect(page.locator('.question > p')).toBeInViewport({ ratio: 1 })
    await expect(answers(page)).toHaveCount(2)
    for (const answer of await answers(page).all()) {
      await expect(answer).toBeInViewport({ ratio: 1 })
      const isCovered = await answer.evaluate((button) => {
        const { left, right, top, bottom } = button.getBoundingClientRect()
        const [middle, y] = [(left + right) / 2, (top + bottom) / 2]
        return ![left + 4, middle, right - 4].every((x) => document.elementFromPoint(x, y) === button)
      })
      expect(isCovered).toBe(false)
    }
    // It has moved at once or not at all: later, it would be under the visitor's finger.
    await expect(answers(page).first()).toBeEnabled()
    await page.waitForTimeout(300)
    expect(await page.evaluate(() => scrollY)).toBe(atFirst)
  })

  test(`"${name}" ${place}: the page stays where the visitor moves it`, async ({ page }) => {
    const { press } = await open(page)
    await page.mouse.click(press.x, press.y)
    await expect(answers(page).first()).toBeVisible()
    await page.evaluate(() => scrollBy({ top: -40, behavior: 'instant' }))
    const at = await page.evaluate(() => scrollY)
    await expect(answers(page).first()).toBeEnabled()
    await page.waitForTimeout(300)
    expect(await page.evaluate(() => scrollY)).toBe(at)
  })

  test(`"${name}" ${place}: pressed twice, or held, answers nothing`, async ({ page }) => {
    const { sent, start, press } = await open(page)
    const question = page.locator('.question')
    const isStillAsked = async (what: string) => {
      await page.waitForTimeout(900)
      await expect(question, what).toBeVisible()
      expect(sent, what).toEqual([])
      if (!isTooLow) {
        await expect(page.locator('.question > p'), what).toBeFocused()
        await page.keyboard.press('Escape')
        await expect(question, what).toHaveCount(0)
      }
      await page.reload()
      await expect(start).toBeVisible()
      await start.evaluate((button, y) => scrollBy({ top: button.getBoundingClientRect().top - y, behavior: 'instant' }), top)
    }
    const top = (await start.boundingBox())!.y
    for (const pause of [0, 80, 300]) {
      await page.mouse.click(press.x, press.y)
      await page.waitForTimeout(pause)
      await page.mouse.click(press.x, press.y)
      await isStillAsked(`two clicks, ${pause} ms`)
      if (!isPhone(page)) continue
      await page.touchscreen.tap(press.x, press.y)
      await page.waitForTimeout(pause)
      await page.touchscreen.tap(press.x, press.y)
      await isStillAsked(`two taps, ${pause} ms`)
    }
    // The second one begins early and ends late.
    await page.mouse.click(press.x, press.y)
    await page.mouse.down()
    await expect(answers(page).first()).toBeEnabled()
    await page.mouse.up()
    await isStillAsked('a second click that is held')
    await start.focus()
    for (let i = 0; i < 40; i += 1) {
      await page.keyboard.down('Enter') // held: it repeats
      await page.waitForTimeout(30)
    }
    await page.keyboard.up('Enter')
    await isStillAsked('Enter, held')
    await start.press('Enter')
    for (let i = 0; i < 6; i += 1) await page.keyboard.press('Enter', { delay: 60 })
    await isStillAsked('Enter, again and again')
  })
}

/** Where "yes" lies under the finger once the question has opened: on the smaller phone
 * the answers of the profile are one above the other. */
const UNDER_THE_FINGER = [
  { path: 'order', name: 'Cancel order', yes: 'Yes, cancel the order', aboveFoot: () => 60 },
  { path: 'profile', name: 'Reset my session', yes: 'Yes, reset', aboveFoot: (width: number) => (width === 360 ? 140 : 0) },
]
for (const { path, name, yes, aboveFoot } of UNDER_THE_FINGER) {
  const prepare = async (page: Page) => {
    const { sent, press } = await openAt(page, { path, name, isTooLow: true, aboveFoot: aboveFoot(page.viewportSize()!.width) })
    const browser = await page.context().newCDPSession(page)
    const isUnderTheFinger = () =>
      page.getByRole('button', { name: yes }).evaluate((button, { x, y }) => {
        const { left, right, top, bottom } = button.getBoundingClientRect()
        return left < x && x < right && top < y && y < bottom
      }, press)
    return {
      sent,
      isUnderTheFinger,
      down: () => browser.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [press] }),
      up: () => browser.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] }),
    }
  }

  test(`"${name}": a second tap that begins early and ends late is no "yes"`, async ({ page }) => {
    test.skip(!isPhone(page), 'needs a finger')
    const { sent, isUnderTheFinger, down, up } = await prepare(page)
    await down()
    await up()
    const answer = page.getByRole('button', { name: yes })
    await expect(answer).toBeVisible()
    expect(await isUnderTheFinger()).toBe(true)
    await page.waitForTimeout(400) // held for longer than half a second, it is no tap
    await down()
    await expect(answer).toBeDisabled({ timeout: 1 })
    await expect(answer).toBeEnabled()
    await up()
    await page.waitForTimeout(400)
    await expect(page.locator('.question')).toBeVisible()
    expect(sent).toEqual([])
    // It has not taken the focus either: Escape still closes the question.
    await expect(page.locator('.question > p')).toBeFocused()
  })

  test(`"${name}": a double tap on a page that is busy is no "yes"`, async ({ page }) => {
    test.skip(!isPhone(page), 'needs a finger')
    test.slow()
    // Without the rule, the tap gets through now and then.
    for (let round = 0; round < 3; round += 1) {
      const { sent, isUnderTheFinger, down, up } = await prepare(page)
      await page.evaluate(() =>
        addEventListener('click', () => {
          // The question is there, and then nothing happens for longer than its first moment.
          setTimeout(() => {
            const end = performance.now() + 1200
            while (performance.now() < end);
          })
        }, { once: true }),
      )
      await down()
      await up()
      await page.waitForTimeout(150)
      await Promise.all([down(), up()])
      await page.waitForTimeout(600)
      expect(sent).toEqual([])
      await expect(page.locator('.question')).toBeVisible()
      expect(await isUnderTheFinger()).toBe(true)
      // A new tap counts.
      await expect(page.getByRole('button', { name: yes })).toBeEnabled()
      await down()
      await up()
      await expect.poll(() => sent).toHaveLength(1)
      await page.unrouteAll({ behavior: 'ignoreErrors' })
    }
  })
}

/** Everything that sticks out sideways, of the page or of its own box, and every part of
 * a line that lies over another. */
const misplaced = (page: Page) =>
  page.evaluate(() => {
    const out: string[] = []
    if (document.documentElement.scrollWidth > innerWidth) out.push('page')
    for (const box of document.querySelectorAll('main .line, main .summary, main .demo-box, main .empty')) {
      const { left, right } = box.getBoundingClientRect()
      for (const part of box.querySelectorAll('*')) {
        const place = part.getBoundingClientRect()
        const isHidden = part.classList.contains('sr-only') || place.width === 0
        if (!isHidden && (place.left < left - 0.5 || place.right > right + 0.5)) {
          out.push(`${part.tagName}.${part.className}`)
        }
      }
    }
    const boxOf = (element: Element) => {
      const { left, right, top, bottom } = element.getBoundingClientRect()
      const box = { left, right, top, bottom }
      // Text can be wider than its element.
      const texts = document.createTreeWalker(element, NodeFilter.SHOW_TEXT)
      while (texts.nextNode()) {
        if (texts.currentNode.parentElement!.classList.contains('sr-only')) continue
        const range = document.createRange()
        range.selectNode(texts.currentNode)
        box.left = Math.min(box.left, range.getBoundingClientRect().left)
        box.right = Math.max(box.right, range.getBoundingClientRect().right)
      }
      return box
    }
    for (const line of document.querySelectorAll('main .line')) {
      const parts = [...line.children].map((part) => ({ name: part.className, ...boxOf(part) }))
      parts.forEach((a, i) => {
        for (const b of parts.slice(i + 1)) {
          const isOver = a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1
          if (isOver) out.push(`${a.name} over ${b.name}`)
        }
      })
    }
    return out
  })

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`cart, order and profile fit every width, with and without the chat, in ${language}`, async ({ page }) => {
    test.slow()
    const { shop, visitor } = await visit(page, { [MOUSE]: 20, [HEADPHONES]: 120 }, language)
    shop.placeOrder(visitor).orderId = LONG_NUMBER
    visitor.cart.set(MOUSE, 20).set(HEADPHONES, 120)
    const height = page.viewportSize()!.height
    const widths = isPhone(page) ? [320, 360, 390] : [721, 1024, 1440]
    for (const path of ['cart', 'order', 'profile']) {
      await page.goto(path)
      await expect(page.locator('main .summary').first()).toBeVisible()
      if (path === 'order') await askToCancel(page)
      if (path === 'cart') {
        // With a note at a line, the longest there is.
        await page.route('**/shop/api/cart', (route) =>
          route.fulfill({ status: 404, json: { error: 'unknown_product' } }),
        )
        await page.locator('.line .link-btn').last().click()
        await expect(page.locator('.line__note p')).toBeVisible()
      }
      for (const width of widths) {
        await page.setViewportSize({ width, height })
        expect.soft(await misplaced(page), `${path} at ${width}`).toEqual([])
        if (isPhone(page)) continue
        await page.getByRole('button', { name: 'Chat', exact: true }).click()
        await expect(dock(page)).toBeVisible()
        expect.soft(await misplaced(page), `${path} at ${width} beside the chat`).toEqual([])
        await page.getByRole('button', { name: TEXTS[language].close }).click()
      }
    }
  })
}

test('cart, order and profile fit a phone whose browser is set to a larger font', async ({ page }) => {
  test.skip(!isPhone(page), 'on a PC there is room')
  test.slow() // many sizes
  const { shop, visitor } = await visit(page, { [MOUSE]: 20, [HEADPHONES]: 120 }, 'pt-BR')
  shop.placeOrder(visitor).orderId = LONG_NUMBER
  visitor.cart.set(MOUSE, 20).set(HEADPHONES, 120)
  const browser = await page.context().newCDPSession(page)
  for (const standard of [20, 24]) {
    await browser.send('Page.setFontSizes', { fontSizes: { standard, fixed: standard - 3 } })
    for (const path of ['cart', 'order', 'profile']) {
      await page.goto(path)
      await expect(page.locator('main .summary').first()).toBeVisible()
      expect(await page.evaluate(() => getComputedStyle(document.documentElement).fontSize)).toBe(`${standard}px`)
      if (path === 'order') await askToCancel(page)
      for (const width of [320, 360, 390]) {
        await page.setViewportSize({ width, height: 740 })
        // A phone makes the page wider than its screen when something does not fit.
        await expect.soft.poll(() => page.evaluate(() => innerWidth), `${path} at ${width} with ${standard}px`).toBe(width)
        expect.soft(await misplaced(page), `${path} at ${width} with ${standard}px`).toEqual([])
      }
    }
  }
})

test('the checkout button is not covered on a phone', async ({ page }) => {
  test.skip(!isPhone(page), 'only a phone has the chat button over the page')
  await visit(page, { [MOUSE]: 1, [HEADPHONES]: 1 }, 'pt-BR')
  for (const [width, height] of [[320, 568], [360, 740]]) {
    await page.setViewportSize({ width, height })
    await page.goto('cart')
    const button = page.getByRole('button', { name: 'Finalizar compra' })
    // Wherever the browser scrolls it to, its middle can be tapped.
    await button.scrollIntoViewIfNeeded()
    const isFree = await button.evaluate((element) => {
      const { left, right, top, bottom } = element.getBoundingClientRect()
      const y = (top + bottom) / 2
      return [0.1, 0.3, 0.5].map((part) => element.contains(document.elementFromPoint(left + (right - left) * part, y)))
    })
    expect(isFree, `at ${width}`).toEqual([true, true, true])
    await button.click()
    await expect(log(page)).toContainText('Posso finalizar este pedido?')
    await page.goBack() // or the chat is still open after loading the page again
    await expect(dock(page)).toBeHidden()
  }
})
