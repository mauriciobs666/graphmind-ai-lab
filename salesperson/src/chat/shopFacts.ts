// Whether a message is only the shop's own report, without a word of the agent. The server
// posts such a message for whatever is about the cart, an order or the address, and when the
// agent's model fails after it has looked something up or changed something (`shop_turn.py`,
// `finish`). `/messages` does not say which one it is.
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
    each: '({price} each)',
    to_free: 'Missing for free shipping: {amount}',
    last_order: 'Your last order:',
    status: 'Status: {status}',
    placed: 'Placed',
    fulfilled: 'Shipped',
    delivered: 'Delivered',
    cancelled: 'Cancelled',
    can_cancel: 'You can cancel it on the order page.',
    no_order: 'You have no order yet.',
    address_next: 'Delivery address for your next order: {address}',
    no_address: 'No delivery address is saved.',
    thanks: 'Thank you for your order! If you need anything else, just write.',
    checkout: "Let's complete your order.",
    ask_add: 'Shall I add {quantity} × {name} to your cart?',
    ask_add_more: 'You already have {have}. Shall I add {products} to your cart?',
    ask_how_many: '{name}: how many would you like?',
    ask_how_many_each: '{names}: how many of each would you like?',
    ask_new_address: 'Which delivery address should I save?',
    ask_which: 'Do you mean {names}?',
    ask_which_any: 'Which product do you mean?',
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
    each: '({price} cada)',
    to_free: 'Falta para o frete grátis: {amount}',
    last_order: 'Seu último pedido:',
    status: 'Situação: {status}',
    placed: 'Registrado',
    fulfilled: 'Enviado',
    delivered: 'Entregue',
    cancelled: 'Cancelado',
    can_cancel: 'Você pode cancelá-lo na página do pedido.',
    no_order: 'Você ainda não tem nenhum pedido.',
    address_next: 'Endereço de entrega do seu próximo pedido: {address}',
    no_address: 'Nenhum endereço de entrega está salvo.',
    thanks: 'Agradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.',
    checkout: 'Vamos concluir o seu pedido.',
    ask_add: 'Adiciono {quantity} × {name} ao seu carrinho?',
    ask_add_more: 'Você já tem {have}. Adiciono {products} ao seu carrinho?',
    ask_how_many: '{name}: quantas unidades você quer?',
    ask_how_many_each: '{names}: quantas unidades de cada produto você quer?',
    ask_new_address: 'Qual endereço de entrega devo salvar?',
    ask_which: 'Você quer dizer {names}?',
    ask_which_any: 'De qual produto você está falando?',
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
    each: '({price} cada uno)',
    to_free: 'Falta para el envío gratis: {amount}',
    last_order: 'Tu último pedido:',
    status: 'Estado: {status}',
    placed: 'Registrado',
    fulfilled: 'Enviado',
    delivered: 'Entregado',
    cancelled: 'Cancelado',
    can_cancel: 'Puedes cancelarlo en la página del pedido.',
    no_order: 'Todavía no tienes ningún pedido.',
    address_next: 'Dirección de entrega de tu próximo pedido: {address}',
    no_address: 'No hay ninguna dirección de entrega guardada.',
    thanks: '¡Gracias por tu pedido! Si necesitas algo más, solo escribe.',
    checkout: 'Vamos a completar tu pedido.',
    ask_add: '¿Agrego {quantity} × {name} a tu carrito?',
    ask_add_more: 'Ya tienes {have}. ¿Agrego {products} a tu carrito?',
    ask_how_many: '{name}: ¿cuántas unidades quieres?',
    ask_how_many_each: '{names}: ¿cuántas unidades quieres de cada producto?',
    ask_new_address: '¿Qué dirección de entrega guardo?',
    ask_which: '¿Te refieres a {names}?',
    ask_which_any: '¿A qué producto te refieres?',
  },
};
type Sentences = (typeof SHOP_SENTENCES)['en'];

/** The regular expression for a sentence: a number for `{quantity}`, `.+` for any other `{…}`. */
const like = (sentence: string) =>
  sentence
    .replace(/[.?*+^$()|[\]\\]/g, '\\$&')
    .replace(/\{quantity\}/g, '\\d+')
    .replace(/\{\w+\}/g, '.+');

/** The parts of a message, between its blank lines. */
function patternsOf(words: Sentences) {
  const money = '\\$[\\d,]+\\.\\d\\d';
  const anyOf = (...sentences: string[]) => `(${sentences.map(like).join('|')})`;
  const each = words.each.split('{price}').map(like).join(money);
  const amounts =
    `(\\n- \\d+ × .+: ${money}( ${each})?)+\\n${like(words.subtotal)}: ${money}` +
    `\\n${like(words.shipping)}: (${money}|${like(words.free)})\\n${like(words.total)}: ${money}`;
  const change = anyOf(words.added, words.removed, words.removed_line, words.cleared);
  const status = words.status.replace('{status}', '');
  const states = anyOf(words.placed, words.fulfilled, words.delivered, words.cancelled);
  const address = like(words.address);
  const whole = (pattern: string) => new RegExp(`^(${pattern})$`);
  return {
    receipt: whole(`${like(words.receipt)}${amounts}\\n${address}\\n${like(words.thanks)}`),
    lastOrder: whole(
      `${like(words.last_order)}${amounts}\\n${like(status)}${states}(\\n${like(words.can_cancel)})?` +
        `|${like(words.no_order)}`,
    ),
    changes: whole(`${change}(\\n${change})*`),
    cart: whole(`${like(words.cart)}${amounts}(\\n${like(words.to_free)})?|${like(words.empty)}`),
    /** The address, products with their prices, or a question of the shop. */
    rest: whole(
      `(- )?.+: ${money}(\\n(- )?.+: ${money})*|(${address}\\n)?${like(words.ask_order)}|` +
        anyOf(
          words.address_next,
          words.no_address,
          words.checkout,
          words.ask_address,
          words.ask_again,
          words.ask_add,
          words.ask_add_more,
          words.ask_how_many,
          words.ask_how_many_each,
          words.ask_new_address,
          words.ask_which,
          words.ask_which_any,
        ),
    ),
  };
}
const PATTERNS = Object.values(SHOP_SENTENCES).map(patternsOf);

export type ShopReport =
  | 'order'
  | 'cartChange'
  /** The cart, the last order, the address, products with their prices, or a question; it says
   * of no change. */
  | 'facts';

/** What the shop alone reports in `text`; `undefined` for any other message. */
export function shopReport(text: string): ShopReport | undefined {
  for (const { receipt, lastOrder, changes, cart, rest } of PATTERNS) {
    const parts = text.split('\n\n');
    let report: ShopReport = 'facts';
    while (receipt.test(parts[0])) {
      parts.shift();
      report = 'order';
    }
    if (lastOrder.test(parts[0])) parts.shift();
    if (parts.length > 1 && changes.test(parts[0]) && cart.test(parts[1])) {
      parts.splice(0, 2);
      if (report === 'facts') report = 'cartChange';
    }
    if (parts.every((part) => cart.test(part) || rest.test(part))) return report;
  }
  return undefined;
}
