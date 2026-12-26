// The visitor's first steps against a real server: docs/plans/cyber-storefront.md
// §5.2 for AC-7 and AC-8, a click that meets a reset, and whether the shop that
// all other tests use (`src/testing/fakeShop.ts`) still answers like the real one.
//
// Needs a seeded falkor-chat server that serves the bundle, and no model:
//   SALESPERSON_E2E_LIVE=1 SALESPERSON_E2E_BASE_URL=http://127.0.0.1:<port>/shop/
// "Reset everyone" clears every visitor of that server, so its test runs only with
// SALESPERSON_E2E_PRESENTER_KEY as well.
import { type APIRequestContext, type Page, expect as baseExpect, test } from '@playwright/test'
import { FakeShop, type Language, fakeCatalogue } from './fakeShop.ts'

const expect = baseExpect.configure({ timeout: 20_000 })

const PRESENTER_KEY = process.env.SALESPERSON_E2E_PRESENTER_KEY

test.skip(!process.env.SALESPERSON_E2E_LIVE, 'needs a real server: SALESPERSON_E2E_LIVE=1')

const HUB = 'usb-c-hub-7-in-1'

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
  const own = ['participantId', 'token', 'visit', 'msgId', 'threadId', 'authorId', 'createdAt', 'detail']
  return own.includes(key) || (key === 'text' && String(value).includes('\n')) ? typeof value : value
}

test('the shop of the other tests answers like the real one', async ({ request }) => {
  test.slow() // many requests
  const fake = new FakeShop((language) => fakeCatalogue(language as Language))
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
  await ask('POST', '/order/advance', who, { transition: 'cancel' })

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
  await ask('POST', '/messages', who, { text: ' ' })
  await ask('POST', '/messages', who, { text: 'oi' })
  await ask('PUT', '/language', who, { language: 'en' })
  await ask('GET', '/state', who)

  // Past the 50 messages of one answer: the oldest, and no more than asked for.
  for (let i = 0; i < 52; i += 1) await ask('POST', '/messages', who, { text: `message ${i}` })
  const page = await ask('GET', '/messages', who)
  expect(page.real).toHaveLength(50)
  expect(page.real[1].text).toBe('oi')
  await ask('GET', '/messages?since=0&limit=200', who)
  await ask('GET', '/messages?limit=201', who)

  await ask('POST', '/reset', who)
  await click({ ...add, opId: 'op-old' }) // from the conversation before
  const after = await ask('GET', '/state', who)
  visits = { real: after.real.visit, fake: after.fake.visit }
  await click({ ...add, opId: 'op-1' }) // counted before, but in another cart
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

  // The chat page comes with U7c; the message goes the way it will take.
  expect((await send(request, 'POST', '/messages', who, { text: 'oi' })).status).toBe(200)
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
