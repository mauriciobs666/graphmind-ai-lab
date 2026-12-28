// Whether a message is only the shop's own report, without a word of the agent. The server
// posts such a message when the agent's model falls silent after it has looked something up
// or changed something (`shop_turn.py`, `finish`), and `/messages` does not say which one it is.
//
// The sentences are those of `falkor-chat`'s `shop_replies.py`; a test compares them. A
// message that is not wholly made of them counts as an answer of the agent.
export const SHOP_SENTENCES = {
  en: {
    cart: 'Your cart:',
    subtotal: 'Subtotal',
    shipping: 'Shipping',
    free: 'free',
    total: 'Total',
    empty: 'Your cart is empty.',
    address: 'Delivery address: {address}',
    ask_order: 'Shall I place this order?',
    ask_address: 'What is your delivery address? I will place the order once I have it.',
    added: 'Added {quantity} × {name}',
    removed: 'Removed {quantity} × {name}',
    removed_line: 'Removed {name}',
    cleared: 'Removed all products',
    receipt: 'Order placed:',
    ask_again: 'You already have {have} × {name}. Add {quantity} more?',
  },
  'pt-BR': {
    cart: 'Seu carrinho:',
    subtotal: 'Subtotal',
    shipping: 'Frete',
    free: 'grátis',
    total: 'Total',
    empty: 'Seu carrinho está vazio.',
    address: 'Endereço de entrega: {address}',
    ask_order: 'Posso finalizar este pedido?',
    ask_address: 'Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.',
    added: 'Adicionado: {quantity} × {name}',
    removed: 'Removido: {quantity} × {name}',
    removed_line: 'Removido: {name}',
    cleared: 'Todos os produtos removidos',
    receipt: 'Pedido feito:',
    ask_again: 'Você já tem {have} × {name}. Adiciono mais {quantity}?',
  },
  es: {
    cart: 'Tu carrito:',
    subtotal: 'Subtotal',
    shipping: 'Envío',
    free: 'gratis',
    total: 'Total',
    empty: 'Tu carrito está vacío.',
    address: 'Dirección de entrega: {address}',
    ask_order: '¿Confirmo este pedido?',
    ask_address: '¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.',
    added: 'Agregado: {quantity} × {name}',
    removed: 'Quitado: {quantity} × {name}',
    removed_line: 'Quitado: {name}',
    cleared: 'Todos los productos quitados',
    receipt: 'Pedido realizado:',
    ask_again: 'Ya tienes {have} × {name}. ¿Agrego {quantity} más?',
  },
};
type Sentences = (typeof SHOP_SENTENCES)['en'];

/** The regular expression for a sentence: `.+` for each `{…}`. */
const like = (sentence: string) =>
  sentence.replace(/[.?*+^$()|[\]\\]/g, '\\$&').replace(/\{\w+\}/g, '.+');

/** The parts of a message, between its blank lines. */
function patternsOf(words: Sentences) {
  const money = '\\$[\\d,]+\\.\\d\\d';
  const amounts =
    `(\\n- \\d+ × .+: ${money})+\\n${like(words.subtotal)}: ${money}` +
    `\\n${like(words.shipping)}: (${money}|${like(words.free)})\\n${like(words.total)}: ${money}`;
  const change = `(${[words.added, words.removed, words.removed_line, words.cleared].map(like).join('|')})`;
  const address = like(words.address);
  const whole = (pattern: string) => new RegExp(`^(${pattern})$`);
  return {
    receipt: whole(`${like(words.receipt)}${amounts}\\n${address}`),
    changes: whole(`${change}(\\n${change})*`),
    cart: whole(`${like(words.cart)}${amounts}|${like(words.empty)}`),
    /** Products with their prices, or a question of the shop. */
    rest: whole(
      `(- )?.+: ${money}(\\n(- )?.+: ${money})*` +
        `|(${address}\\n)?${like(words.ask_order)}|${like(words.ask_address)}|${like(words.ask_again)}`,
    ),
  };
}
const PATTERNS = Object.values(SHOP_SENTENCES).map(patternsOf);

export type ShopReport =
  | 'order'
  | 'cartChange'
  /** The cart, products with their prices, or a question; it says of no change. */
  | 'facts';

/** What the shop alone reports in `text`; `undefined` for any other message. */
export function shopReport(text: string): ShopReport | undefined {
  for (const { receipt, changes, cart, rest } of PATTERNS) {
    const parts = text.split('\n\n');
    let report: ShopReport = 'facts';
    while (receipt.test(parts[0])) {
      parts.shift();
      report = 'order';
    }
    if (parts.length > 1 && changes.test(parts[0]) && cart.test(parts[1])) {
      parts.splice(0, 2);
      if (report === 'facts') report = 'cartChange';
    }
    if (parts.every((part) => cart.test(part) || rest.test(part))) return report;
  }
  return undefined;
}
