// Locale-aware currency/date formatting helpers (docs/plans/salesperson-ui.md
// §5.1's S12c row). No caller exists yet in this tree — S14's cart/order
// panels (prices) and profile/presenter views (timestamps, `joinedAt`) are
// the first intended consumers — so these are exercised by their own unit
// tests (`./format.test.ts`) rather than by a rendered screen.
//
// Both wrap the platform `Intl` APIs directly rather than adding a
// dependency: `Intl.NumberFormat`/`Intl.DateTimeFormat` already take a BCP
// 47 locale tag, which is exactly what `useLocale()` returns.

/** Formats a numeric amount as currency for the given locale. Defaults to
 * USD because nothing in this catalog carries a currency of its own
 * (§2.1/§2.3's `Product` shape has no currency field) — a caller with a
 * different currency passes it explicitly. */
export function formatCurrency(amount: number, locale: string, currency = 'USD'): string {
  return new Intl.NumberFormat(locale, { style: 'currency', currency }).format(amount);
}

const PRICE = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });
const ROUND_PRICE = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  trailingZeroDisplay: 'stripIfInteger',
});

/** A price or total of the shop: `$1,234.56` in all three languages, so the
 * pages and the agent write the same (docs/plans/cyber-storefront.md §3.2). */
export function formatPrice(amount: number): string {
  return PRICE.format(amount);
}

/** An amount in a shop rule ("free shipping from $150"): no cents when round. */
export function formatRuleAmount(amount: number): string {
  return ROUND_PRICE.format(amount);
}

/** Formats a timestamp (epoch ms, matching this API's wire format — e.g.
 * `joinedAt`, `createdAt`, §5.2) or a `Date` for the given locale. */
export function formatDate(
  value: number | Date,
  locale: string,
  options: Intl.DateTimeFormatOptions = { dateStyle: 'medium', timeStyle: 'short' },
): string {
  const date = value instanceof Date ? value : new Date(value);
  return new Intl.DateTimeFormat(locale, options).format(date);
}

function formatUsd(amount: number, locale: string, options: Intl.NumberFormatOptions): string {
  return new Intl.NumberFormat(locale, { style: 'currency', currency: 'USD', ...options })
    .formatToParts(amount)
    .map((part) => (part.type === 'currency' && part.value === '$' ? 'US$' : part.value))
    .join('');
}

/** An amount really spent, in US dollars, always with "US$" (`formatCurrency`
 * gives a bare "$" in English). Rounded down to whole cents, as the server
 * does in its terminal, so a total below US$10 never reads as US$10. */
export function formatSpend(amount: number, locale: string): string {
  return formatUsd(amount, locale, { roundingMode: 'floor' });
}

/** A spending step: "US$10", "US$2.50". */
export function formatSpendStep(amount: number, locale: string): string {
  return formatUsd(amount, locale, {
    trailingZeroDisplay: 'stripIfInteger',
    maximumFractionDigits: 9,
  });
}
