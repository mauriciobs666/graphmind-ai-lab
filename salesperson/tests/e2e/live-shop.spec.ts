// The visitor's first steps against a real server: docs/plans/cyber-storefront.md
// §5.2 for AC-7 and AC-8, a click that meets a reset, and whether the shop that
// all other tests use (`src/testing/fakeShop.ts`) still answers like the real one.
// Then the chat (AC-3), and the way from the cart to an order and back (AC-4, AC-9, AC-13).
//
// Needs a seeded falkor-chat server that serves the bundle. The tests of the chat run
// only if its agent is on; `scripts/stub_llm_server.py` is enough of a model. Orders are
// placed only by one that plays the agent: start the stub with `--agent right`.
//   SALESPERSON_E2E_LIVE=1 SALESPERSON_E2E_BASE_URL=http://127.0.0.1:<port>/shop/
// "Reset everyone" clears every visitor of that server, so its test runs only with
// SALESPERSON_E2E_PRESENTER_KEY as well.
import { type APIRequestContext, type Page, expect as baseExpect, test } from '@playwright/test'
import { FakeShop, type Language, fakeCatalogue } from './fakeShop.ts'

const expect = baseExpect.configure({ timeout: 20_000 })

const PRESENTER_KEY = process.env.SALESPERSON_E2E_PRESENTER_KEY

test.skip(!process.env.SALESPERSON_E2E_LIVE, 'needs a real server: SALESPERSON_E2E_LIVE=1')

const HUB = 'usb-c-hub-7-in-1'
const MOUSE = 'wireless-mouse-pro'
const ADDRESS = '12 Elm Street, Springfield, IL 62704'
/** What the stub's agent takes for an address and an order (`shop_agent_scripts.json`, S1). */
const DELIVER = `Deliver it to ${ADDRESS}.`
/** After that, it orders what the shop has just shown (`extraMessage`). */
const AGREE = 'Yes, exactly that, please.'

interface Answer {
  status: number
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  body: any
}

async function send(
  request: APIRequestContext,
  method: string,
  route: string,
  authorization?: string,
  data?: unknown,
): Promise<Answer> {
  const response = await request.fetch(`api${route}`, {
    method,
    data,
    headers: authorization ? { Authorization: authorization } : {},
  })
  return { status: response.status(), body: await response.json() }
}

const authorizationOf = (page: Page) =>
  page.evaluate(() => {
    const { participantId, token } = JSON.parse(localStorage.getItem('salesperson.participant')!)
    return `Bearer ${participantId}.${token}`
  })

const dialog = (page: Page) => page.getByRole('dialog')
const languageMenu = (page: Page) => page.getByRole('banner').getByRole('combobox')
const isPhone = (page: Page) => page.viewportSize()!.width <= 720
const cartLink = (page: Page) => page.locator('.cart-link')

/** Requests of the page that need or make a visitor. */
function visitorRequests(page: Page) {
  const seen: string[] = []
  page.on('request', (request) => {
    const { pathname } = new URL(request.url())
    if (pathname.startsWith('/shop/api/') && pathname !== '/shop/api/catalog') {
      seen.push(`${request.method()} ${pathname}`)
    }
  })
  return seen
}

/** What differs between two servers on every run is reduced to its type. */
function comparable(value: unknown, key = ''): unknown {
  if (Array.isArray(value)) return value.map((entry) => comparable(entry))
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, comparable(v, k)]))
  }
  // `null` until the server has the photo's file.
  if (key === 'imageUrl') return 'photo'
  const own = ['participantId', 'token', 'visit', 'msgId', 'threadId', 'authorId', 'createdAt', 'detail', 'orderId', 'placedAt', 'updatedAt']
  return own.includes(key) ? typeof value : value
}

/** Whether the server has an agent that answers. */
async function hasAgent(request: APIRequestContext) {
  const { body } = await send(request, 'POST', '/session', undefined, { displayName: 'Probe', language: 'en' })
  const who = `Bearer ${body.participantId}.${body.token}`
  await send(request, 'POST', '/messages', who, { text: 'hi' })
  return (await send(request, 'GET', '/state', who)).body.turn.state !== 'idle'
}

test('the shop of the other tests answers like the real one', async ({ request }) => {
  test.setTimeout(300_000) // many requests, and a turn for each message
  const fake = new FakeShop((language) => fakeCatalogue(language as Language))
  fake.hasAgent = await hasAgent(request)
  const ask = async (method: string, route: string, who?: { real: string; fake: string }, body?: unknown) => {
    const [path, query] = route.split('?')
    const real = await send(request, method, route, who?.real, body)
    const faked = fake.answer({
      method,
      path: `/shop/api${path}`,
      query: new URLSearchParams(query),
      authorization: who?.fake ?? null,
      body,
    }) as Answer
    expect.soft(comparable(faked), `${method} ${route} ${JSON.stringify(body)}`).toEqual(comparable(real))
    return { real: real.body, fake: faked.body }
  }

  await ask('GET', '/health')
  for (const language of ['en', 'pt-BR', 'es', 'fr']) await ask('GET', `/catalog?language=${language}`)
  await ask('POST', '/session', undefined, { displayName: ' ', language: 'fr' })
  await ask('POST', '/session', undefined, { displayName: 'Ada', language: 'fr' })
  const joined = await ask('POST', '/session', undefined, { displayName: 'Ada', language: 'es' })
  const bearer = ({ participantId, token }: { participantId: string; token: string }) =>
    `Bearer ${participantId}.${token}`
  const who = { real: bearer(joined.real), fake: bearer(joined.fake) }

  /** One click, each server with its own `visit`. */
  let visits = { real: joined.real.visit, fake: joined.fake.visit }
  const click = async (body: Record<string, unknown>) => {
    const real = await send(request, 'POST', '/cart', who.real, { visit: visits.real, ...body })
    const faked = fake.answer({
      method: 'POST',
      path: '/shop/api/cart',
      query: new URLSearchParams(),
      authorization: who.fake,
      body: { visit: visits.fake, ...body },
    })
    expect.soft(comparable(faked), `click ${JSON.stringify(body)}`).toEqual(comparable(real))
  }

  /** One message, and the agent's answer as the real server gave it. */
  const say = async (text: string) => {
    await ask('POST', '/messages', who, { text })
    if (!fake.hasAgent) return
    const turn = async () => (await send(request, 'GET', '/state', who.real)).body.turn.state
    await expect.poll(turn).toBe('idle')
    const { body } = await send(request, 'GET', '/messages?limit=200', who.real)
    fake.reply(fake.visitors[0], body.at(-1).text)
  }

  for (const [method, route] of [
    ['GET', '/state'],
    ['GET', '/messages'],
    ['POST', '/messages'],
    ['POST', '/cart'],
    ['PUT', '/language'],
    ['POST', '/checkout'],
    ['POST', '/reset'],
  ]) {
    await ask(method, route) // no credential
  }
  await ask('GET', '/state', who)
  await ask('POST', '/checkout', who)
  for (const body of [
    { orderId: 'order-none', transition: 'cancel' },
    { orderId: 'order-none', transition: 'lose' },
    { transition: 'cancel' },
    { orderId: 'a b', transition: 'lose' },
  ]) {
    await ask('POST', '/order/advance', who, body)
  }

  const add = { opId: 'op-1', productId: HUB, op: 'add', quantity: 2 }
  await click(add)
  await click(add) // a repeat
  await click({ opId: 'op-2', productId: 'smart-home-hub', op: 'add' })
  await click({ opId: 'op-3', productId: HUB, op: 'remove', quantity: 1 })
  await click({ opId: 'op-4', productId: 'smart-home-hub', op: 'remove' })
  await click({ opId: 'op-5', productId: '27-inch-4k-monitor', op: 'add' }) // free shipping
  for (const bad of [
    { productId: 'nope' },
    { opId: 'op 1' },
    { quantity: 21 },
    { quantity: 0 },
    { op: 'set' },
    { visit: 'ended' },
    { visit: 'a b' },
  ]) {
    await click({ ...add, opId: 'op-bad', ...bad })
  }
  await ask('GET', '/state', who)

  await ask('POST', '/checkout', who)
  await ask('GET', '/messages', who)
  await ask('PUT', '/language', who, { language: 'pt-BR' })
  await ask('PUT', '/language', who, { language: 'fr' })
  await ask('GET', '/messages', who)
  // The opener follows the cart at each change of the language, until the visitor writes.
  for (const productId of [HUB, '27-inch-4k-monitor']) {
    await click({ opId: `op-out-${productId}`, productId, op: 'remove', quantity: 1 })
  }
  await ask('PUT', '/language', who, { language: 'es' })
  await ask('GET', '/messages', who)
  await click({ ...add, opId: 'op-6' })
  await ask('PUT', '/language', who, { language: 'pt-BR' })
  await ask('GET', '/messages', who)
  await ask('POST', '/messages', who, { text: ' ' })
  await ask('POST', '/messages', who, { text: 'a\0b' })
  await ask('POST', '/messages', who, { text: 'x'.repeat(2001) })
  await say('  oi\n  tudo bem? ')
  await ask('PUT', '/language', who, { language: 'en' })
  await ask('GET', '/state', who)

  // A checkout says its text once, and again after another message or another cart.
  for (let i = 0; i < 2; i += 1) await ask('POST', '/checkout', who)
  await ask('GET', '/messages', who)
  await click({ ...add, opId: 'op-7' })
  await ask('POST', '/checkout', who)
  await say('one more')
  await ask('POST', '/checkout', who)
  await ask('GET', '/messages', who)

  if (fake.hasAgent) {
    await ask('POST', '/messages', who, { text: 'first' })
    await expect
      .poll(async () => (await send(request, 'GET', '/state', who.real)).body.turn.state)
      .toBe('thinking')
    await ask('GET', '/state', who)
    await ask('POST', '/messages', who, { text: 'too early' })
    await ask('POST', '/checkout', who)
    await expect
      .poll(async () => (await send(request, 'GET', '/state', who.real)).body.turn.state)
      .toBe('idle')
    const { body } = await send(request, 'GET', '/messages?limit=200', who.real)
    fake.reply(fake.visitors[0], body.at(-1).text)
    await ask('GET', '/state', who)
  }

  // Past the 50 messages of one answer: the oldest, and no more than asked for.
  for (let i = 0; fake.visitors[0].messages.length <= 52; i += 1) await say(`message ${i}`)
  const page = await ask('GET', '/messages', who)
  expect(page.real).toHaveLength(50)
  expect(page.real[1].text).toBe('  oi\n  tudo bem? ')
  await ask('GET', '/messages?since=0&limit=200', who)
  await ask('GET', '/messages?limit=201', who)
  await ask('GET', '/messages?since=yesterday', who)

  await ask('POST', '/reset', who)
  await click({ ...add, opId: 'op-old' }) // from the conversation before
  const after = await ask('GET', '/state', who)
  visits = { real: after.real.visit, fake: after.fake.visit }
  await click({ ...add, opId: 'op-1' }) // counted before, but in another cart

  // An order, which only the agent places.
  await ask('POST', '/reset', who)
  const { real, fake: faked } = await ask('GET', '/state', who)
  visits = { real: real.visit, fake: faked.visit }
  await ask('PUT', '/language', who, { language: 'en' })
  await click({ opId: 'op-8', productId: MOUSE, op: 'add', quantity: 2 })
  await ask('POST', '/checkout', who)
  if (!fake.hasAgent) return
  const [visitor] = fake.visitors
  await say(DELIVER)
  if (!(await send(request, 'GET', '/state', who.real)).body.order) return // a stub that only talks
  visitor.address = ADDRESS
  fake.placeOrder(visitor)
  await ask('GET', '/state', who)
  await ask('POST', '/checkout', who)
  await click({ opId: 'op-9', productId: HUB, op: 'add' })
  await ask('POST', '/checkout', who) // now with the address
  /** One change, each server with its own number of the order. */
  const advance = async (transition: string) => {
    const orderId = (await send(request, 'GET', '/state', who.real)).body.order.orderId
    const real = await send(request, 'POST', '/order/advance', who.real, { orderId, transition })
    const faked = fake.answer({
      method: 'POST',
      path: '/shop/api/order/advance',
      query: new URLSearchParams(),
      authorization: who.fake,
      body: { orderId: visitor.order!.orderId, transition },
    })
    expect.soft(comparable(faked), transition).toEqual(comparable(real))
  }
  await ask('POST', '/order/advance', who, { orderId: 'order-none', transition: 'cancel' })
  for (const transition of ['deliver', 'fulfill', 'fulfill', 'cancel', 'deliver', 'deliver']) {
    await advance(transition)
    await ask('GET', '/state', who)
  }
  await ask('POST', '/reset', who)
  await ask('GET', '/state', who)
})

test('AC-7: every product without a name, then the first "Add to cart"', async ({ page, request }) => {
  test.slow() // fifteen product pages
  const requests = visitorRequests(page)
  await page.goto('')
  await expect(page.getByRole('main').getByRole('article')).toHaveCount(4)
  for (const { productId, name } of fakeCatalogue('en').products) {
    await page.goto(`product/${productId}`)
    await expect(page.getByRole('heading', { level: 1, name, exact: true })).toBeVisible()
  }
  for (const path of ['cart', 'order', 'profile']) {
    await page.goto(path)
    await expect(cartLink(page)).toHaveAccessibleName('Cart, empty')
    await expect(dialog(page)).toHaveCount(0)
  }
  expect(requests).toEqual([])

  await page.goto(`product/${HUB}`)
  await page.getByRole('button', { name: 'Increase quantity' }).click()
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await expect(dialog(page)).toBeVisible()
  expect(requests).toEqual([])
  await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('2 in your cart.')).toBeVisible()
  await expect(cartLink(page)).toHaveAccessibleName('Cart, 2 items')

  const { body } = await send(request, 'GET', '/state', await authorizationOf(page))
  expect(body).toMatchObject({
    profile: { name: 'Ada' },
    cart: { items: [{ productId: HUB, quantity: 2 }], total: 94.98 },
    language: 'en',
  })

  // Two more, and still there after a reload.
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await expect(page.getByText('4 in your cart.')).toBeVisible()
  await page.reload()
  await expect(page.getByText('4 in your cart.')).toBeVisible()
  await expect(dialog(page)).toHaveCount(0)
})

test('AC-7: the first opening of the chat', async ({ page, request }) => {
  await page.goto('products')
  const button = page.getByRole('button', { name: 'Chat', exact: true })
  await button.click()
  await expect(page.locator('#chat-dock')).toBeHidden()
  await page.getByRole('textbox', { name: 'Your name' }).fill('Grace')
  await page.getByRole('button', { name: 'Continue' }).click()
  await expect(page.locator('#chat-dock')).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Chat with the salesperson' })).toBeFocused()
  const { body } = await send(request, 'GET', '/state', await authorizationOf(page))
  expect(body).toMatchObject({ profile: { name: 'Grace' }, cart: { items: [] } })
})

test('AC-8: browse in Spanish, add, give a name, change to Portuguese, write', async ({ page, request }) => {
  await page.goto(`product/${HUB}`)
  await languageMenu(page).selectOption('Español')
  await page.getByRole('button', { name: 'Agregar al carrito' }).click()
  await page.getByRole('textbox', { name: 'Tu nombre' }).fill('Lucía')
  await page.getByRole('button', { name: 'Continuar' }).click()
  await expect(page.getByText('1 en tu carrito.')).toBeVisible()
  const who = await authorizationOf(page)
  const state = async () => (await send(request, 'GET', '/state', who)).body
  expect(await state()).toMatchObject({ language: 'es', languageLocked: false })

  await languageMenu(page).selectOption('Português (Brasil)')
  await expect(page.getByText('1 no seu carrinho.')).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('lang', 'pt-BR')
  expect(await state()).toMatchObject({ language: 'pt-BR', languageLocked: false })

  await page.getByRole('button', { name: 'Chat', exact: true }).click()
  await page.getByRole('textbox', { name: 'Sua mensagem' }).fill('oi')
  await page.keyboard.press('Enter')
  await expect(page.getByRole('log').getByText('oi', { exact: true })).toBeVisible()
  if (isPhone(page)) await page.getByRole('button', { name: 'Fechar chat' }).click()
  await expect(languageMenu(page).getByRole('option', { name: 'English' })).toBeDisabled()
  await page.reload()
  await expect(page.getByText('1 no seu carrinho.')).toBeVisible()

  // A reset opens it again, in the same language.
  expect((await send(request, 'POST', '/reset', who)).status).toBe(200)
  await expect(languageMenu(page).getByRole('option', { name: 'English' })).toBeEnabled()
  await expect(cartLink(page)).toHaveAccessibleName('Carrinho vazio')
  await expect(page.locator('html')).toHaveAttribute('lang', 'pt-BR')
})

test('a click that meets a reset is not in the new cart, and the next one is', async ({ page, request }) => {
  await page.goto(`product/${HUB}`)
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  const who = await authorizationOf(page)

  // The click leaves the page, then the reset of another tab reaches the server first.
  await page.route('**/shop/api/cart', async (route) => {
    await send(request, 'POST', '/reset', who)
    await route.continue()
  })
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await expect(page.getByText(/Nothing was added to your cart/)).toBeVisible()
  await expect(cartLink(page)).toHaveAccessibleName('Cart, empty')
  expect((await send(request, 'GET', '/state', who)).body.cart.items).toEqual([])

  await page.unroute('**/shop/api/cart')
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  await expect(page.getByText(/Nothing was added/)).toHaveCount(0)
})

test('an answer lost on the way: the click is repeated and counted once', async ({ page, request }) => {
  await page.goto(`product/${HUB}`)
  let lost = 0
  await page.route('**/shop/api/cart', async (route) => {
    if (lost > 0) return route.continue()
    lost += 1
    await route.fetch() // the server counts it
    await route.abort('connectionreset')
  })
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 in your cart.')).toBeVisible()
  expect(lost).toBe(1)
  const { body } = await send(request, 'GET', '/state', await authorizationOf(page))
  expect(body.cart.items).toMatchObject([{ productId: HUB, quantity: 1 }])
})

test('after "Reset everyone" the visitor is back on the front page, in English', async ({ page, request }) => {
  test.skip(!PRESENTER_KEY, 'clears every visitor: needs SALESPERSON_E2E_PRESENTER_KEY')
  await page.goto(`product/${HUB}`)
  await languageMenu(page).selectOption('Español')
  await page.getByRole('button', { name: 'Agregar al carrito' }).click()
  await page.getByRole('textbox', { name: 'Tu nombre' }).fill('Lucía')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 en tu carrito.')).toBeVisible()

  const { body } = await send(request, 'POST', '/presenter/session', undefined, { key: PRESENTER_KEY })
  await send(request, 'POST', '/presenter/reset-all', `Bearer presenter.${body.token}`)
  await expect(page).toHaveURL(/\/shop\/?$/)
  await expect(page.locator('html')).toHaveAttribute('lang', 'en')
  await expect(cartLink(page)).toHaveAccessibleName('Cart, empty')

  // A new visitor from here on: asked again, with a cart of their own.
  await page.goto(`product/${HUB}`)
  await page.getByRole('button', { name: 'Add to cart' }).click()
  await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
  await page.keyboard.press('Enter')
  await expect(page.getByText('1 in your cart.')).toBeVisible()
})

test.describe('the chat', () => {
  const log = (page: Page) => page.getByRole('log')
  const field = (page: Page) => page.locator('#chat-dock').getByRole('textbox')
  const note = (page: Page) => page.locator('#chat-dock').getByRole('status')
  const chatButton = (page: Page) => page.getByRole('button', { name: 'Chat', exact: true })
  const messages = (page: Page) => log(page).getByRole('listitem')
  const PAGES = ['', 'products', `product/${HUB}`, 'cart', 'order', 'profile']

  async function openChat(page: Page) {
    await page.goto('')
    await chatButton(page).click()
    await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
    await page.keyboard.press('Enter')
    await expect(log(page)).toBeVisible()
    return authorizationOf(page)
  }

  test.beforeEach(async ({ request }) => {
    test.skip(!(await hasAgent(request)), 'needs a server with an agent')
    test.slow()
  })

  test('AC-3: asked and answered on all six pages, and as it was after each change', async ({ page, request }) => {
    const who = await openChat(page)
    let top = 0
    for (const [i, path] of PAGES.entries()) {
      if (i > 0) {
        if (isPhone(page)) await page.getByRole('button', { name: 'Close chat' }).click()
        await page.locator(`a[href="/shop/${path}"]`).first().evaluate((link: HTMLElement) => link.click())
        await expect(page).toHaveURL(new RegExp(`/shop/${path}$`))
        if (isPhone(page)) await chatButton(page).click()
        await expect(field(page)).toHaveValue(`unsent ${i - 1}`)
        // This close to the end the list goes to the end; the exact place is in `chat.spec.ts`.
        const now = await log(page).evaluate((list) => list.scrollTop)
        expect(Math.abs(now - top)).toBeLessThan(40)
      }
      await field(page).fill(`question ${i}`)
      await page.keyboard.press('Enter')
      await expect(log(page).getByText(`question ${i}`)).toBeInViewport()
      await expect(note(page)).toContainText('The salesperson is answering')
      await expect(messages(page)).toHaveCount(1 + 2 * (i + 1)) // with the greeting
      await expect(note(page)).toBeEmpty()
      await expect(messages(page).last()).toBeInViewport()
      await field(page).fill(`unsent ${i}`)
      top = await log(page).evaluate((list) => {
        list.scrollTop = Math.floor((list.scrollHeight - list.clientHeight) / 2)
        return list.scrollTop
      })
    }
    // The same conversation as the server's, also after a reload.
    const { body } = await send(request, 'GET', '/messages', who)
    const texts = body.map(({ text }: { text: string }) => text)
    const shown = () => log(page).locator('.msg__text').allTextContents()
    expect((await shown()).slice(1)).toEqual(texts)
    await page.reload()
    // A phone's chat is a step of the history, so there it is still open.
    if (!isPhone(page)) await chatButton(page).click()
    await expect(messages(page)).toHaveCount(13)
    expect((await shown()).slice(1)).toEqual(texts)
  })

  test('a second "yes" that is lost is not taken for sent, one whose answer is lost is', async ({ page, request }) => {
    const who = await openChat(page)
    const yes = async () => {
      await field(page).fill('yes')
      await page.keyboard.press('Enter')
    }
    await yes()
    await expect(messages(page)).toHaveCount(3)
    await expect(note(page)).toBeEmpty() // the turn is over a moment after its answer

    await page.route('**/shop/api/messages', (route) =>
      route.request().method() === 'POST' ? route.abort('connectionreset') : route.continue(),
    )
    await yes()
    await expect(note(page)).toContainText('Your message was not sent. Please send it again.')
    await expect(field(page)).toHaveValue('yes')
    await expect(messages(page)).toHaveCount(3)

    await page.unroute('**/shop/api/messages')
    await page.route('**/shop/api/messages', async (route) => {
      if (route.request().method() !== 'POST') return route.continue()
      await route.fetch() // the server has it
      await route.abort('connectionreset')
    })
    await yes()
    await expect(messages(page)).toHaveCount(5)
    await expect(field(page)).toHaveValue('')
    await expect(note(page)).toBeEmpty()
    const { body } = await send(request, 'GET', '/messages', who)
    expect(body.filter(({ text }: { text: string }) => text === 'yes')).toHaveLength(2)
  })

  test('the opener of a checkout, rewritten in another language, then a reset', async ({ page, request }) => {
    const who = await openChat(page)
    const { visit } = (await send(request, 'GET', '/state', who)).body
    await send(request, 'POST', '/cart', who, { visit, opId: 'op-1', productId: HUB, op: 'add', quantity: 2 })
    await send(request, 'POST', '/checkout', who)
    await expect(messages(page).first()).toContainText('Your cart:\n- 2 × USB-C Hub 7-in-1: $79.98')
    if (isPhone(page)) await page.getByRole('button', { name: 'Close chat' }).click()
    await languageMenu(page).selectOption('Español')
    if (isPhone(page)) await chatButton(page).click()
    await expect(messages(page).first()).toContainText('Tu carrito:')
    await expect(messages(page)).toHaveCount(1)
    await send(request, 'POST', '/reset', who)
    await expect(messages(page).first()).toContainText('Te damos la bienvenida a Synthwire, Ada.')
    await expect(messages(page)).toHaveCount(1)
  })
  /** A visitor in front of the cart, with two mice in it put there by clicking. */
  async function fillCart(page: Page) {
    await page.goto(`product/${MOUSE}`)
    await page.getByRole('button', { name: 'Increase quantity' }).click()
    await page.getByRole('button', { name: 'Add to cart' }).click()
    await page.getByRole('textbox', { name: 'Your name' }).fill('Ada')
    await page.keyboard.press('Enter')
    await page.getByRole('link', { name: 'View cart' }).click()
    await expect(page.getByRole('heading', { level: 1, name: 'Your cart' })).toBeVisible()
    return authorizationOf(page)
  }
  const totals = (page: Page) => page.locator('.sum dd').allTextContents()
  const closeOnPhone = async (page: Page) => {
    if (isPhone(page)) await page.getByRole('button', { name: 'Close chat' }).click()
  }

  test('AC-4: clicks and the chat change the same cart, also while the agent answers', async ({ page, request }) => {
    const who = await fillCart(page)
    await chatButton(page).click()
    await field(page).fill('Add 2 Webcam HD 1080p to my cart.')
    await page.keyboard.press('Enter')
    await expect(note(page)).toContainText('The salesperson is answering')
    await closeOnPhone(page)
    await page.getByRole('button', { name: 'Increase quantity of Wireless Mouse Pro' }).click()
    const quantity = (name: string) => page.getByRole('status', { name: `Quantity of ${name}` })
    await expect(quantity('Wireless Mouse Pro')).toHaveText('3')
    const inCart = async () =>
      Object.fromEntries(
        (await send(request, 'GET', '/state', who)).body.cart.items.map(
          (item: { productId: string; quantity: number }) => [item.productId, item.quantity],
        ),
      )
    await expect(quantity('Webcam HD 1080p')).toHaveText('2')
    expect(await inCart()).toEqual({ [MOUSE]: 3, 'webcam-hd-1080p': 2 })
    // What came from the chat can be changed and removed by clicking.
    await page.getByRole('button', { name: 'Decrease quantity of Webcam HD 1080p' }).click()
    await expect(quantity('Webcam HD 1080p')).toHaveText('1')
    await page.getByRole('button', { name: 'Remove Webcam HD 1080p' }).click()
    await expect(page.getByText('Webcam HD 1080p is no longer in your cart.')).toBeVisible()
    expect(await inCart()).toEqual({ [MOUSE]: 3 })
  })

  test('AC-13 and AC-9: checkout, the order, its way, and the reset', async ({ page, request }) => {
    const who = await fillCart(page)
    expect(await totals(page)).toEqual(['$59.98', '$15.00', '$74.98'])
    await page.evaluate(() => Object.assign(window, { isSamePage: true }))
    await page.getByRole('button', { name: 'Checkout' }).click()
    await expect(messages(page)).toHaveCount(1) // the agent speaks first
    await expect(messages(page).first()).toContainText('- 2 × Wireless Mouse Pro: $59.98')
    await expect(messages(page).first()).toContainText('What is your delivery address?')
    const state = async () => (await send(request, 'GET', '/state', who)).body
    expect(await state()).toMatchObject({ order: null, languageLocked: false })

    // The language can still be changed, and the message follows.
    await closeOnPhone(page)
    await languageMenu(page).selectOption('Español')
    await expect(page.getByRole('heading', { level: 1, name: 'Tu carrito' })).toBeVisible()
    await languageMenu(page).selectOption('English')
    await expect(page.getByRole('heading', { level: 1, name: 'Your cart' })).toBeVisible()
    if (isPhone(page)) await chatButton(page).click()
    await expect(messages(page).first()).toContainText('Your cart:')

    await field(page).fill(DELIVER)
    await page.keyboard.press('Enter')
    await expect(messages(page).last()).toContainText('Order placed:')
    await closeOnPhone(page)
    await expect(page.getByText('Your cart is empty.')).toBeVisible()
    await page.locator('a[href="/shop/order"]').first().evaluate((link: HTMLElement) => link.click())
    const { order } = await state()
    await expect(page.getByText(order.orderId)).toBeVisible()
    await expect(page.locator('.status')).toHaveText('Placed')
    // The visitor's address may be a later one than the order's.
    await expect(page.getByRole('main')).not.toContainText(ADDRESS)
    expect(await totals(page)).toEqual(['$59.98', '$15.00', '$74.98'])
    await page.getByRole('button', { name: 'Mark as shipped' }).click()
    await expect(page.locator('.status')).toHaveText('Shipped')
    await expect(page.getByRole('button', { name: 'Cancel order' })).toHaveCount(0)
    await page.getByRole('button', { name: 'Mark as delivered' }).click()
    await expect(page.locator('.status')).toHaveText('Delivered')
    expect((await state()).order.status).toBe('delivered')

    await page.locator('a[href="/shop/profile"]').first().evaluate((link: HTMLElement) => link.click())
    const address = page.getByRole('main').getByText(ADDRESS)
    await expect(address).toBeVisible()
    await page.getByRole('button', { name: 'Reset my session' }).click()
    await page.getByRole('button', { name: 'Yes, reset' }).click()
    await expect(page.getByText(/Your session was reset/)).toBeVisible()
    await expect(address).toHaveCount(0)
    await expect(languageMenu(page).getByRole('option', { name: 'Español' })).toBeEnabled()
    expect(await state()).toMatchObject({ profile: { name: 'Ada', deliveryAddress: null }, order: null })

    // On without a reload, as the same visitor.
    await page.locator('a[href="/shop/products"]').first().evaluate((link: HTMLElement) => link.click())
    await page.locator(`main a[href="/shop/product/${HUB}"]`).first().click()
    await page.getByRole('button', { name: 'Add to cart' }).click()
    await expect(page.getByText('1 in your cart.')).toBeVisible()
    await expect(dialog(page)).toHaveCount(0)
    expect(await page.evaluate(() => 'isSamePage' in window)).toBe(true)
    expect(await authorizationOf(page)).toBe(who)
  })

  test('an order can be cancelled', async ({ page, request }) => {
    const who = await fillCart(page)
    await send(request, 'POST', '/checkout', who)
    await send(request, 'POST', '/messages', who, { text: DELIVER })
    await expect.poll(async () => (await send(request, 'GET', '/state', who)).body.order?.status).toBe('placed')
    await page.goto('order')
    await page.getByRole('button', { name: 'Cancel order' }).click()
    await page.getByRole('button', { name: 'Yes, cancel the order' }).click()
    await expect(page.locator('.status')).toHaveText('Cancelled')
    expect((await send(request, 'GET', '/state', who)).body.order.status).toBe('cancelled')
  })

  test('a checkout asked while the agent answers comes after the answer', async ({ page }) => {
    await fillCart(page)
    await chatButton(page).click()
    await expect(log(page)).toBeVisible() // nothing is sent before
    await field(page).fill('Hello')
    await page.keyboard.press('Enter')
    await expect(note(page)).toContainText('The salesperson is answering')
    await closeOnPhone(page)
    await page.getByRole('button', { name: 'Checkout' }).click()
    await expect(note(page)).toContainText('Your checkout comes right after this answer.')
    await expect(messages(page).last()).toContainText('2 × Wireless Mouse Pro')
    await expect(messages(page)).toHaveCount(4) // greeting, question, answer, checkout
    await expect(note(page)).toBeEmpty()
  })

  test('AC-9: "Cancel order" asks first, and means the order on the page', async ({ page, request }) => {
    const who = await fillCart(page)
    const order = async () => (await send(request, 'GET', '/state', who)).body.order
    /** The cart becomes an order, as in the chat. */
    const placeOrder = async (text: string, before?: string) => {
      const checkout = async () => (await send(request, 'POST', '/checkout', who)).status
      await expect.poll(checkout).toBe(200) // not before the turn of the last order is over
      await send(request, 'POST', '/messages', who, { text })
      await expect.poll(async () => (await order())?.orderId ?? before).not.toBe(before)
      return order()
    }
    const first = await placeOrder(DELIVER)
    await page.locator('a[href="/shop/order"]').first().evaluate((link: HTMLElement) => link.click())
    await expect(page.getByText(first.orderId)).toBeVisible()
    const start = page.getByRole('button', { name: 'Cancel order' })
    const yes = page.getByRole('button', { name: 'Yes, cancel the order' })
    await start.click()
    await expect(page.getByText(`Cancel order ${first.orderId} for $74.98? This cannot be undone.`)).toBeFocused()
    await page.keyboard.press('Escape')
    await expect(start).toBeFocused()
    expect(await order()).toEqual(first)
    await start.click()

    // A second order, of which the page does not read before the click.
    let isHeld = true
    await page.route('**/shop/api/state', async (route) => {
      while (isHeld) await new Promise((resolve) => setTimeout(resolve, 100))
      await route.continue().catch(() => {}) // the page may have given up on it
    })
    await page.route('**/shop/api/order/advance', async (route) => {
      isHeld = false
      await route.continue()
    })
    const { visit } = (await send(request, 'GET', '/state', who)).body
    await send(request, 'POST', '/cart', who, { visit, opId: 'op-2', productId: HUB, op: 'add', quantity: 1 })
    const second = await placeOrder(AGREE, first.orderId)
    expect(second.total).not.toBe(first.total)
    await yes.click()
    await expect(page.getByText('A newer order had already been placed, so nothing was changed.')).toBeVisible()
    await expect(page.locator('.facts__code')).toHaveText(second.orderId)
    expect(await order()).toEqual(second)

    await start.click()
    await expect(page.getByText(`Cancel order ${second.orderId} for `)).toBeFocused()
    await yes.click()
    await expect(page.locator('.status')).toHaveText('Cancelled')
    expect(await order()).toMatchObject({ orderId: second.orderId, status: 'cancelled' })
  })
})
