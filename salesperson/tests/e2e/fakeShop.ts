// `/shop/api` for a browser test: `src/testing/fakeShop.ts` behind `page.route()`.
// The catalogue comes from the real content file, so real text lengths are laid
// out, in all three languages.
import { readFileSync } from 'node:fs'
import type { Page, Route } from '@playwright/test'
import { type CatalogueFile, type Language, catalogueFrom } from '../../src/testing/catalogueFile.ts'
import { FakeShop, type ShopAnswer, type ShopRequest } from '../../src/testing/fakeShop.ts'

export { FakeShop, type Language, type ShopRequest }

const file = JSON.parse(
  readFileSync(
    new URL('../../../falkor-chat/scripts/data/catalog.json', import.meta.url),
    'utf8',
  ),
) as CatalogueFile

export const fakeCatalogue = (language: Language) => catalogueFrom(file, language)

/** Answers every API call of `page` as `shop` does, or as `intercept` says. */
export async function serveShop(
  page: Page,
  shop: FakeShop,
  /** `answer()` has the request's effect; call it and abort the route, and the
   * answer was lost on the way. */
  intercept: (route: Route, request: ShopRequest, answer: () => ShopAnswer) => unknown = () => false,
) {
  await page.route('**/shop/api/**', async (route) => {
    const url = new URL(route.request().url())
    const request: ShopRequest = {
      method: route.request().method(),
      path: url.pathname,
      query: url.searchParams,
      authorization: route.request().headers()['authorization'] ?? null,
      body: route.request().postDataJSON(),
    }
    const answer = () => shop.answer(request)
    if (await intercept(route, request, answer)) return
    const { status, body } = answer()
    await route.fulfill({ status, json: body })
  })
}

export interface FakeShopOptions {
  /** Pieces in the cart of a visitor who has given a name. Without it, nobody has. */
  cartQuantities?: number[]
  /** The language chosen on an earlier visit. */
  language?: Language
}

/** `serveShop` with at most one visitor. Returns the requests that no page of the
 * shop should make. */
export async function fakeShop(page: Page, { cartQuantities, language = 'en' }: FakeShopOptions = {}) {
  const shop = new FakeShop((asked) => fakeCatalogue(asked as Language))
  await serveShop(page, shop)
  const stored: Record<string, unknown> = { 'salesperson.language': language }
  if (cartQuantities) {
    const { participantId, token, displayName, cart } = shop.join('Ada', language)
    cartQuantities.forEach((quantity, i) => cart.set(`product-${i}`, quantity))
    stored['salesperson.participant'] = { participantId, token, displayName, language }
  }
  await page.addInitScript((entries) => {
    for (const [key, value] of Object.entries(entries)) {
      window.localStorage.setItem(key, JSON.stringify(value))
    }
  }, stored)
  return shop.unexpected
}
