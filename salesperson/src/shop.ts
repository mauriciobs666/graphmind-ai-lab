// The shop's name (docs/requirements/cyber-storefront.md, FR-10). It is a name,
// not text to translate, so it lives here and the locale files receive it as
// `{{shop}}`. The wordmark colours the second part.
const WORDMARK = ['Synth', 'wire'] as const;

export const SHOP_NAME = WORDMARK.join('');
export { WORDMARK };
