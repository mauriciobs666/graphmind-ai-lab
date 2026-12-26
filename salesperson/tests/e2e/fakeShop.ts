// The slice of `/shop/api` the storefront pages reach, answered in the browser
// by `page.route()` with the contract of docs/plans/cyber-storefront.md §3.3.
// The catalogue comes from the real content file, so real text lengths are laid
// out, in all three languages.
import { readFileSync } from 'node:fs'
import type { Page } from '@playwright/test'
import { type CatalogueFile, type Language, catalogueFrom } from '../../src/testing/catalogueFile.ts'

export type { Language }

const file = JSON.parse(
  readFileSync(
    new URL('../../../falkor-chat/scripts/data/catalog.json', import.meta.url),
    'utf8',
  ),
) as CatalogueFile

export const fakeCatalogue = (language: Language) => catalogueFrom(file, language)

const PARTICIPANT = { participantId: 'p-e2e', token: 'tok-e2e', displayName: 'Ada', language: 'en' }

export interface FakeShopOptions {
  /** Pieces in the cart of a visitor who has given a name. Without it, nobody has. */
  cartQuantities?: number[]
  /** The language the shop starts in. Works on the built bundle only. */
  language?: Language
}

/** Answers every API call of the storefront; anything unexpected gets a 500
 * and is listed in the returned array. */
export async function fakeShop(page: Page, { cartQuantities, language = 'en' }: FakeShopOptions = {}) {
  const unexpected: string[] = []
  await page.route('**/shop/api/**', (route) => {
    const url = new URL(route.request().url())
    const authorization = route.request().headers()['authorization']
    if (url.pathname === '/shop/api/catalog' && !authorization) {
      const language = url.searchParams.get('language') as Language
      return route.fulfill({ json: fakeCatalogue(language) })
    }
    if (url.pathname === '/shop/api/state' && authorization && cartQuantities) {
      return route.fulfill({
        json: {
          profile: { name: PARTICIPANT.displayName, deliveryAddress: null },
          cart: {
            items: cartQuantities.map((quantity, i) => ({
              productId: `product-${i}`,
              name: `Product ${i}`,
              quantity,
              price: 10,
            })),
            subtotal: 0,
            shipping: 0,
            total: 0,
          },
          order: null,
          turn: { state: 'idle', queuePosition: 0, lastTurn: null },
        },
      })
    }
    unexpected.push(`${route.request().method()} ${url.pathname}${url.search}`)
    return route.fulfill({ status: 500, json: { error: 'unexpected_in_test' } })
  })
  if (cartQuantities) {
    await page.addInitScript((session) => {
      window.localStorage.setItem('salesperson.participant', JSON.stringify(session))
    }, PARTICIPANT)
  }
  if (language !== 'en') {
    // Until the language menu exists, nothing in the shop can change it, so the
    // bundle's own start value is replaced.
    await page.route('**/shop/assets/*.js', async (route) => {
      const response = await route.fetch()
      const script = await response.text()
      const start = /lng:(["'`])en\1(?=,fallbackLng)/
      if (!start.test(script)) throw new Error('fakeShop: the start language was not found')
      await route.fulfill({ response, body: script.replace(start, `lng:"${language}"`) })
    })
  }
  return unexpected
}
