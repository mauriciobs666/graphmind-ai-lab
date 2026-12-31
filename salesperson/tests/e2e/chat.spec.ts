// The chat in a real browser: what only layout, scrolling, real focus and the phone's
// Back button can show (docs/plans/cyber-storefront.md §5.2, AC-3). What is sent, and
// what happens when that fails, is in `src/chat/Chat.test.tsx`; the same chat against a
// real server in `live-shop.spec.ts`.
import { type Locator, type Page, expect as baseExpect, test } from '@playwright/test'
import { FakeShop, type Language, fakeCatalogue, serveShop } from './fakeShop.ts'

// Room for a busy machine; what is asserted does not depend on it.
const expect = baseExpect.configure({ timeout: 15_000 })

const PAGES = ['', 'products', 'product/usb-c-hub-7-in-1', 'cart', 'order', 'profile']
const WORDS = {
  en: { send: 'Send', close: 'Close chat' },
  'pt-BR': { send: 'Enviar', close: 'Fechar chat' },
  es: { send: 'Enviar', close: 'Cerrar chat' },
}

const isPhone = (page: Page) => page.viewportSize()!.width <= 720
const dock = (page: Page) => page.locator('#chat-dock')
const log = (page: Page) => page.getByRole('log')
const field = (page: Page) => dock(page).getByRole('textbox')
const newButton = (page: Page) => page.getByRole('button', { name: 'New message' })
/** "Chat" in all three languages. */
const openChat = (page: Page) => page.getByRole('button', { name: 'Chat', exact: true }).click()

/** Where the list stands, and how far it could go. */
const placeOf = (page: Page) =>
  log(page).evaluate((list) => ({
    top: Math.round(list.scrollTop),
    end: list.scrollHeight - list.clientHeight,
  }))
const isAtEnd = async (page: Page) => {
  const { top, end } = await placeOf(page)
  return end - top < 3
}

/** A visitor with `messages` in the chat, alternately their own and the agent's. */
async function visit(page: Page, messages: string[] = [], language: Language = 'en') {
  const shop = new FakeShop((asked) => fakeCatalogue(asked as Language))
  shop.hasAgent = true
  const visitor = shop.join('Ada', language)
  messages.forEach((text, i) => shop.say(visitor, i % 2 ? 'assistant' : 'user', text))
  await serveShop(page, shop)
  const { participantId, token, displayName } = visitor
  await page.addInitScript((session) => {
    localStorage.setItem('salesperson.participant', JSON.stringify(session))
    localStorage.setItem('salesperson.language', JSON.stringify(session.language))
  }, { participantId, token, displayName, language })
  return { shop, visitor }
}
const chatter = (count: number) =>
  Array.from({ length: count }, (_, i) => `Message ${i}. ${'Something about a speaker. '.repeat(1 + (i % 3))}`)

/** To another page by a link of the shop; on a phone the chat over it is closed first
 * and opened again there. */
async function goTo(page: Page, path: string, language: Language) {
  if (isPhone(page)) {
    await page.getByRole('button', { name: WORDS[language].close }).click()
    await expect(dock(page)).toBeHidden()
  }
  // Without the phone menu, where most of them are.
  await page.locator(`a[href="/shop/${path}"]`).first().evaluate((link: HTMLElement) => link.click())
  await expect(page).toHaveURL(new RegExp(`/shop/${path}$`))
  await expect(page.locator('main h1')).toBeAttached()
  if (isPhone(page)) await openChat(page)
}

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`AC-3: the chat stays as it was on all six pages, in ${language}`, async ({ page }) => {
    test.slow()
    const { shop, visitor } = await visit(page, chatter(70), language)
    await page.goto('')
    await openChat(page)
    await expect(log(page).getByRole('listitem')).toHaveCount(71) // and the greeting
    await expect.poll(() => isAtEnd(page)).toBe(true)

    for (const [i, path] of PAGES.entries()) {
      if (i > 0) {
        await goTo(page, path, language)
        await expect(field(page)).toHaveValue(`unsent ${i - 1}`)
        expect((await placeOf(page)).top).toBe(500)
      }
      await field(page).fill(`message from page ${i}`)
      await page.getByRole('button', { name: WORDS[language].send, exact: true }).click()
      await expect(field(page)).toHaveValue('')
      await expect(log(page).getByText(`message from page ${i}`)).toBeInViewport()
      shop.reply(visitor, `answer ${i}`)
      await expect(log(page).getByText(`answer ${i}`, { exact: true })).toBeInViewport()
      await expect(log(page).getByRole('listitem')).toHaveCount(73 + 2 * i)

      await field(page).fill(`unsent ${i}`)
      await log(page).evaluate((list) => (list.scrollTop = 500))
      await expect.poll(async () => (await placeOf(page)).top).toBe(500)
    }
    expect(shop.unexpected).toEqual([])
  })
}

test('a new message moves the list only for a visitor who was at its end', async ({ page }) => {
  const { shop, visitor } = await visit(page, chatter(30))
  await page.goto('')
  await openChat(page)
  await expect.poll(() => isAtEnd(page)).toBe(true)
  await field(page).focus()
  shop.say(visitor, 'assistant', 'first news')
  await expect(log(page).getByText('first news')).toBeInViewport()
  await expect(newButton(page)).toHaveCount(0)

  await log(page).evaluate((list) => (list.scrollTop = 100))
  shop.say(visitor, 'assistant', 'second news')
  await expect(newButton(page)).toBeVisible()
  expect((await placeOf(page)).top).toBe(100)
  await expect(log(page).getByText('second news')).not.toBeInViewport()
  await expect(field(page)).toBeFocused() // nothing took the focus
  await newButton(page).click()
  await expect(log(page).getByText('second news')).toBeInViewport()
  await expect(newButton(page)).toHaveCount(0)

  // The visitor's own way to the end takes the button away as well.
  await log(page).evaluate((list) => (list.scrollTop = 100))
  shop.say(visitor, 'assistant', 'third news')
  await expect(newButton(page)).toBeVisible()
  await log(page).focus()
  await page.keyboard.press('End')
  await expect(newButton(page)).toHaveCount(0)
})

test('an answer longer than the screen is read from its beginning', async ({ page }) => {
  const { shop, visitor } = await visit(page, chatter(10))
  await page.goto('')
  await openChat(page)
  await expect.poll(() => isAtEnd(page)).toBe(true)
  shop.say(visitor, 'assistant', `The beginning.\n${'A line of the answer.\n'.repeat(80)}The end.`)
  const answer = log(page).getByText(/^The beginning/)
  await expect(answer).toBeVisible()
  const [list, box] = [(await log(page).boundingBox())!, (await answer.boundingBox())!]
  expect(box.y).toBeGreaterThanOrEqual(list.y)
  expect(box.y).toBeLessThan(list.y + 60)
  await expect(newButton(page)).toHaveCount(0)
})

test('the page does not move, and its place stays, when the chat gets a message', async ({ page }) => {
  test.skip(isPhone(page), 'on a phone the page is behind the chat')
  const { shop, visitor } = await visit(page, chatter(30))
  await page.goto('products')
  await expect(page.getByRole('main').getByRole('article').first()).toBeVisible()
  await openChat(page)
  await page.evaluate(() => window.scrollTo(0, 400))
  shop.say(visitor, 'assistant', 'news')
  await expect(log(page).getByText('news', { exact: true })).toBeInViewport()
  expect(await page.evaluate(() => window.scrollY)).toBe(400)
})

test('the chat makes no page longer that fits the screen', async ({ page }) => {
  test.skip(isPhone(page), 'on a phone the chat is over the page')
  await visit(page, chatter(30))
  await page.goto('order')
  await expect(page.locator('main h1')).toBeVisible()
  const more = () => page.evaluate(() => document.documentElement.scrollHeight - innerHeight)
  expect(await more()).toBe(0)
  await openChat(page)
  await expect(field(page)).toBeInViewport({ ratio: 1 })
  expect(await more()).toBe(0) // or a scroll bar would appear and push the page aside
})

test('Back closes the phone\'s chat and stays on the page; on a PC it changes the page', async ({ page }) => {
  await visit(page, ['hi'])
  await page.goto('products')
  await page.getByRole('main').getByRole('article').first().getByRole('link').first().click()
  await expect(page).toHaveURL(/\/product\//)
  const url = page.url()
  await openChat(page)
  await expect(dock(page)).toBeVisible()
  await field(page).fill('half a')
  await page.goBack()
  if (!isPhone(page)) {
    await expect(page).toHaveURL(/\/products$/)
    await expect(dock(page)).toBeVisible()
    return
  }
  await expect(dock(page)).toBeHidden()
  expect(page.url()).toBe(url)
  await openChat(page)
  await expect(field(page)).toHaveValue('half a')
  // Closed with its button, the chat leaves nothing behind in the history.
  await page.getByRole('button', { name: 'Close chat' }).click()
  await expect(dock(page)).toBeHidden()
  expect(page.url()).toBe(url)
  await page.goBack()
  await expect(page).toHaveURL(/\/products$/)
  await expect(dock(page)).toBeHidden()
})

test('a chat opened on a phone held sideways closes with Back once it is upright', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC is not turned')
  await visit(page, chatter(3))
  const upright = page.viewportSize()!
  await page.setViewportSize({ width: 844, height: 390 })
  await page.goto('products')
  await page.goto('order')
  await openChat(page)
  await field(page).fill('half a')
  await page.setViewportSize(upright)
  await expect(field(page)).toHaveValue('half a')
  await expect.poll(() => page.evaluate(() => history.state?.usr?.chatFor)).toBeTruthy()
  await page.goBack()
  await expect(dock(page)).toBeHidden()
  await expect(page).toHaveURL(/\/order$/)
  await page.goBack()
  await expect(page).toHaveURL(/\/products$/)
})

test('a Back right after the chat has become an entry of the history closes it too', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC is not turned')
  await visit(page, chatter(3))
  const upright = page.viewportSize()!
  await page.setViewportSize({ width: 844, height: 390 })
  await page.goto('order')
  await openChat(page)
  await page.evaluate(() => {
    const push = history.pushState.bind(history)
    history.pushState = (...entry) => {
      push(...entry)
      history.back()
    }
  })
  await page.setViewportSize(upright)
  await expect(dock(page)).toBeHidden()
  await expect(page).toHaveURL(/\/order$/)
})

test('the longest note leaves "Send" on a low screen, also with a larger font', async ({ page }) => {
  await visit(page, chatter(3))
  await page.goto('order')
  await openChat(page)
  await field(page).fill('A long text for a low screen.\n'.repeat(9))
  await page.route('**/shop/api/**', (route) => route.abort())
  await page.getByRole('button', { name: 'Send' }).click()
  await expect(dock(page).getByRole('status')).toContainText('No connection')
  for (const [width, height, font] of [[844, 390, 16], [667, 375, 16], [320, 568, 24], [360, 640, 24]]) {
    await page.setViewportSize({ width, height })
    await page.evaluate((size) => (document.documentElement.style.fontSize = `${size}px`), font)
    await expect(page.getByRole('button', { name: 'Send' })).toBeInViewport({ ratio: 1 })
    await expect(page.getByRole('button', { name: 'Close chat' })).toBeInViewport({ ratio: 1 })
  }
})

test('a phone that is turned keeps the chat open, and Back closes it afterwards', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC is not turned')
  await visit(page, chatter(20))
  const upright = page.viewportSize()!
  await page.goto('order')
  await openChat(page)
  await field(page).fill('half a')
  await expect.poll(() => isAtEnd(page)).toBe(true)
  await page.setViewportSize({ width: upright.height, height: upright.width })
  await expect(field(page)).toBeInViewport()
  await expect(page.getByRole('heading', { name: 'Your order' })).toBeVisible()
  await page.setViewportSize(upright)
  await expect(field(page)).toHaveValue('half a')
  await expect.poll(() => isAtEnd(page)).toBe(true)
  await page.goBack()
  await expect(dock(page)).toBeHidden()
  await expect(page).toHaveURL(/\/order$/)
})

test('a phone\'s keyboard leaves the text field and the newest message in view', async ({ page }) => {
  test.skip(!isPhone(page), 'a PC has no keyboard on its screen')
  await visit(page, chatter(20))
  // Phones differ: here the keyboard covers the page and only the seen part changes.
  await page.addInitScript(() => {
    const full = Object.getOwnPropertyDescriptor(VisualViewport.prototype, 'height')!.get!
    Object.defineProperty(VisualViewport.prototype, 'height', {
      get() {
        const keyboard = window.innerWidth < 340 ? 253 : 300 // a small phone's is lower
        return full.call(this) - (document.activeElement?.tagName === 'TEXTAREA' ? keyboard : 0)
      },
    })
  })
  await page.goto('')
  await openChat(page)
  await field(page).focus()
  await page.evaluate(() => window.visualViewport!.dispatchEvent(new Event('resize')))
  const seen = page.viewportSize()!.height - 300
  await expect.poll(async () => (await dock(page).boundingBox())!.height).toBe(seen)
  const bottomOf = async (part: Locator) => {
    const box = (await part.boundingBox())!
    return box.y + box.height
  }
  const composer = page.locator('.composer')
  expect(await bottomOf(composer)).toBeLessThanOrEqual(seen)
  // The list follows the new height a moment later.
  const last = log(page).getByRole('listitem').last()
  const covered = async () => (await bottomOf(last)) - (await composer.boundingBox())!.y
  await expect.poll(covered).toBeLessThanOrEqual(0)

  // The worst of it: a very small phone, a long text, and the longest note.
  await page.setViewportSize({ width: 320, height: 568 })
  await field(page).fill('A long message. '.repeat(40))
  await page.route('**/shop/api/**', (route) => route.abort())
  await page.keyboard.press('Enter')
  await expect(dock(page).getByRole('status')).toContainText('the chat checks whether it arrived')
  await page.evaluate(() => window.visualViewport!.dispatchEvent(new Event('resize')))
  await expect.poll(async () => (await dock(page).boundingBox())!.height).toBe(568 - 253)
  const send = (await page.locator('.composer__send').boundingBox())!
  expect(send.y + send.height).toBeLessThanOrEqual(568 - 253)
})

test.describe('a list whose height changes in the same step as its place', () => {
  test.skip(({ viewport }) => viewport!.width > 720, 'a PC has no keyboard on its screen')
  /** Moves the list to `top`, or by `by`, and gives the dock a height, before the browser
   * tells the page of either. */
  const moveAndResize = (page: Page, move: { top?: number; by?: number }, height: string) =>
    log(page).evaluate(
      (list, { move, height }) => {
        list.scrollTop = move.top ?? list.scrollTop + move.by!
        list.closest<HTMLElement>('.dock')!.style.setProperty('--visible-height', height)
      },
      { move, height },
    )
  const heightOf = async (page: Page) => (await dock(page).boundingBox())!.height

  test('the newest message stays in view when it gets lower, and higher again', async ({ page }) => {
    const { shop, visitor } = await visit(page, chatter(20))
    await page.goto('')
    await openChat(page)
    await expect.poll(() => isAtEnd(page)).toBe(true)
    await moveAndResize(page, { by: -3 }, '400px')
    await expect.poll(() => heightOf(page)).toBe(400)
    await expect.poll(() => isAtEnd(page)).toBe(true)
    await moveAndResize(page, { by: -3 }, '640px')
    await expect.poll(() => heightOf(page)).toBe(640)
    shop.say(visitor, 'assistant', 'news')
    await expect(log(page).getByText('news', { exact: true })).toBeInViewport()
    await expect(newButton(page)).toHaveCount(0)
  })

  test('the newest message stays in view when the keyboard is there before the list is drawn', async ({ page }) => {
    await visit(page, chatter(20))
    await page.goto('')
    await page.getByRole('button', { name: 'Chat', exact: true }).evaluate(async (button: HTMLElement) => {
      const part = document.querySelector<HTMLElement>('.dock')!
      const isListThere = new Promise<void>((done) => {
        new MutationObserver(() => part.querySelector('[role="log"]') && done()).observe(part, {
          childList: true,
          subtree: true,
        })
      })
      button.click()
      await isListThere // the browser has not drawn it yet
      part.style.setProperty('--visible-height', '400px')
    })
    await expect.poll(() => heightOf(page)).toBe(400)
    await expect.poll(() => isAtEnd(page)).toBe(true)
  })

  test('a visitor who has just gone back in the conversation is left there', async ({ page }) => {
    await visit(page, chatter(20))
    await page.goto('')
    await openChat(page)
    await expect.poll(() => isAtEnd(page)).toBe(true)
    await moveAndResize(page, { top: 100 }, '400px')
    await expect.poll(() => heightOf(page)).toBe(400)
    // Two frames: the page has heard of both by then.
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))))
    expect((await placeOf(page)).top).toBe(100)
  })
})

test('long words, long texts and big letters fit into the chat', async ({ page }) => {
  const long = `https://example.org/${'a'.repeat(200)}`
  await visit(page, [
    long,
    'Your cart:\n- 2 × USB-C Hub 7-in-1: $94.98\n- 1 × 27-inch 4K Monitor: $329.00\nSubtotal: $423.98\nShipping: free\nTotal: $423.98\n\nWhat is your delivery address?',
  ])
  await page.goto('')
  await openChat(page)
  await field(page).fill('A long message. '.repeat(120))
  const check = async (what: string) => {
    const sticksOut = await dock(page).evaluate((part) => {
      const { left, right, bottom } = part.getBoundingClientRect()
      return [...part.querySelectorAll('*')]
        .filter((element) => element.checkVisibility() && !element.classList.contains('sr-only'))
        .filter((element) => {
          const box = element.getBoundingClientRect()
          const isInList = element.closest('.chat__list') !== null
          return box.left < left - 0.5 || box.right > right + 0.5 || (!isInList && box.bottom > bottom + 0.5)
        })
        .map((element) => element.className || element.tagName)
    })
    expect(sticksOut, what).toEqual([])
    const list = await log(page).evaluate((part) => [part.scrollWidth - part.clientWidth, part.clientHeight])
    expect(list[0], what).toBeLessThanOrEqual(0)
    expect(list[1], what).toBeGreaterThan(100) // the conversation still has room
  }
  await check('as it is')
  const { width, height } = page.viewportSize()!
  if (isPhone(page)) await page.setViewportSize({ width: 320, height: 568 })
  await check('narrow')
  await page.setViewportSize({ width, height })
  await page.addStyleTag({ content: 'html { font-size: 24px !important }' })
  await check('big letters')

  const lines = await log(page).getByText(/^Your cart/).evaluate((text) => {
    const range = document.createRange()
    range.selectNodeContents(text)
    return new Set([...range.getClientRects()].map(({ top }) => Math.round(top))).size
  })
  expect(lines).toBeGreaterThanOrEqual(7)
})

test('every text of the chat has the contrast of WCAG AA', async ({ page }) => {
  const { shop, visitor } = await visit(page, ['hi', 'hello', 'one more'])
  await page.goto('')
  await openChat(page)
  await expect(log(page).getByRole('listitem')).toHaveCount(4)
  const low = () =>
    dock(page).evaluate((part) => {
      const canvas = document.createElement('canvas').getContext('2d', { willReadFrequently: true })!
      const rgb = (color: string) => {
        canvas.fillStyle = '#000'
        canvas.fillStyle = color
        canvas.fillRect(0, 0, 1, 1)
        return [...canvas.getImageData(0, 0, 1, 1).data].slice(0, 3)
      }
      const light = (color: number[]) =>
        color
          .map((v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4))
          .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0)
      const behind = (element: Element): string => {
        const color = getComputedStyle(element).backgroundColor
        return /, 0\)$|transparent/.test(color) && element.parentElement
          ? behind(element.parentElement)
          : color
      }
      const ratio = (a: string, b: string) => {
        const [x, y] = [light(rgb(a)), light(rgb(b))]
        return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)
      }
      const found: string[] = []
      for (const element of part.querySelectorAll('*')) {
        const hasText = [...element.childNodes].some((n) => n.nodeType === 3 && n.textContent!.trim())
        if (!element.checkVisibility() || (!hasText && element.tagName !== 'TEXTAREA')) continue
        const value = ratio(getComputedStyle(element).color, behind(element))
        if (value < 4.5) found.push(`${element.className}: ${value.toFixed(2)}`)
      }
      const area = part.querySelector('textarea')!
      const hint = ratio(getComputedStyle(area, '::placeholder').color, behind(area))
      if (hint < 4.5) found.push(`placeholder: ${hint.toFixed(2)}`)
      return found
    })
  expect(await low()).toEqual([])
  await log(page).evaluate((list) => (list.scrollTop = 0))
  shop.fail(visitor)
  await expect(dock(page).getByRole('status')).not.toBeEmpty()
  expect(await low()).toEqual([])
})

/** The shop's own word on a change or an order, as the server writes it. */
const FACTS = {
  en: 'Added 1 × Wireless Mouse Pro\n\nYour cart:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99',
  'pt-BR':
    'Pedido feito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nEndereço de entrega: Rua das Flores, 12\nAgradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.',
  es: 'Agregado: 1 × Wireless Mouse Pro\n\nTu carrito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99',
}
const NOTES = {
  en: {
    slow: 'This is taking longer than usual.',
    noAnswer: 'No answer came to your last message.',
    facts: 'Your cart was changed, as shown above.',
  },
  'pt-BR': {
    slow: 'Está demorando mais do que o normal.',
    noAnswer: 'A sua última mensagem ficou sem resposta.',
    facts: 'O seu pedido foi feito, como mostrado acima.',
  },
  es: {
    slow: 'Está tardando más de lo habitual.',
    noAnswer: 'Tu último mensaje quedó sin respuesta.',
    facts: 'Tu carrito se modificó, como se muestra arriba.',
  },
}

for (const language of ['en', 'pt-BR', 'es'] as Language[]) {
  test(`AC-3: a model that does not answer, before and after a change, in ${language}`, async ({ page }) => {
    const { shop, visitor } = await visit(page, chatter(20), language)
    const notes = NOTES[language]
    const status = dock(page).getByRole('status')
    const send = page.getByRole('button', { name: WORDS[language].send, exact: true })
    /** The note is seen whole, and with it the newest message and "Send". */
    const seeAll = async () => {
      const note = (await status.locator('p').last().boundingBox())!
      const frame = (await status.boundingBox())!
      expect(note.y).toBeGreaterThanOrEqual(frame.y)
      expect(note.y + note.height).toBeLessThanOrEqual(frame.y + frame.height + 1)
      await expect(send).toBeInViewport({ ratio: 1 })
      await expect.poll(() => isAtEnd(page)).toBe(true)
    }
    await page.clock.install()
    await page.goto('')
    await openChat(page)
    await expect.poll(() => isAtEnd(page)).toBe(true)

    await field(page).fill('one')
    await send.click()
    await expect(status.locator('.chat__busy')).toBeVisible()
    await page.clock.runFor(13_000)
    await expect(status).not.toContainText(notes.slow)
    await page.clock.runFor(3000)
    await expect(status).toContainText(notes.slow)
    await seeAll()
    shop.fail(visitor)
    await page.clock.runFor(2500)
    await expect(status).toContainText(notes.noAnswer)
    await expect(status).not.toContainText(notes.slow)
    await seeAll()

    await field(page).fill('two')
    await send.click()
    await expect(status.locator('.chat__busy')).toBeVisible()
    shop.say(visitor, 'assistant', FACTS[language])
    shop.fail(visitor)
    await page.clock.runFor(4500)
    await expect(status).toContainText(notes.facts)
    await expect(status).not.toContainText(notes.noAnswer)
    await seeAll()

    await field(page).fill('three')
    await send.click()
    await expect(status.locator('.chat__busy')).toBeVisible()
    shop.say(visitor, 'assistant', 'answer three')
    shop.fail(visitor)
    await page.clock.runFor(4500)
    await expect(log(page).getByText('answer three')).toBeInViewport()
    await expect(status).toBeEmpty()
  })
}
