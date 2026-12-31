import { describe, expect, it, vi } from 'vitest';
import { SHOP_SENTENCES, shopReport } from './shopFacts';

type Language = keyof typeof SHOP_SENTENCES;

// As the server wrote them to the thread, when its model fell silent after a change.
const MESSAGES: Record<Language, { change: string; order: string; cart: string; question: string }> = {
  en: {
    change:
      'Added 1 × Wireless Mouse Pro\n\nYour cart:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99\nMissing for free shipping: $120.01',
    order:
      'Order placed:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99\nDelivery address: 12 Elm Street, Springfield, IL 62704\nThank you for your order! If you need anything else, just write.',
    cart: 'Your cart:\n- 2 × Mechanical Keyboard K200: $179.98 ($89.99 each)\nSubtotal: $179.98\nShipping: free\nTotal: $179.98',
    question: 'Delivery address: 12 Elm Street\nShall I place this order?',
  },
  'pt-BR': {
    change:
      'Adicionado: 1 × Wireless Mouse Pro\n\nSeu carrinho:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nFalta para o frete grátis: $120.01',
    order:
      'Pedido feito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nEndereço de entrega: Rua das Flores, 12\nAgradecemos o seu pedido! Se precisar de mais alguma coisa, é só escrever.',
    cart: 'Seu carrinho:\n- 2 × Mechanical Keyboard K200: $1,179.98 ($589.99 cada)\nSubtotal: $1,179.98\nFrete: grátis\nTotal: $1,179.98',
    question: 'Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.',
  },
  es: {
    change:
      'Agregado: 1 × Wireless Mouse Pro\n\nTu carrito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99\nFalta para el envío gratis: $120.01',
    order:
      'Pedido realizado:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99\nDirección de entrega: Calle Mayor 12\n¡Gracias por tu pedido! Si necesitas algo más, solo escribe.',
    cart: 'Tu carrito:\n- 2 × Mechanical Keyboard K200: $179.98 ($89.99 cada uno)\nSubtotal: $179.98\nEnvío: gratis\nTotal: $179.98',
    question: '¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.',
  },
};

describe.each(Object.keys(MESSAGES) as Language[])('in %s', (language) => {
  const { change, order, cart, question } = MESSAGES[language];
  const texts = SHOP_SENTENCES[language];
  const { empty, cleared, removed_line, removed, ask_again } = texts;
  const lastOrder = (status: string, ...more: string[]) =>
    [texts.last_order, ...cart.split('\n').slice(1), texts.status.replace('{status}', status), ...more].join('\n');
  const placed = lastOrder(texts.placed, texts.can_cancel);
  const nextAddress = texts.address_next.replace('{address}', '12 Elm Street');

  it.each([
    ['a change', change, 'cartChange'],
    ['a change and its question', `${change}\n\n${question}`, 'cartChange'],
    ['a change and products with prices', `${change}\n\n- A: $1.00\n- B 2.0: $1,299.99\n\nC: $5.00`, 'cartChange'],
    ['a line taken out', `${removed_line.replace('{name}', 'X')}\n\n${empty}`, 'cartChange'],
    [
      'several changes',
      `${removed.replace('{quantity}', '2').replace('{name}', 'X')}\n${cleared}\n\n${empty}`,
      'cartChange',
    ],
    ['the cart alone', cart, 'facts'],
    ['the cart and its question', `${cart}\n\n${question}`, 'facts'],
    ['an empty cart', empty, 'facts'],
    ['a price', 'Wireless Mouse Pro: $29.99', 'facts'],
    ['a list and a price', '- A: $1.00\n- B 2.0: $1,299.99\n\nC: $5.00', 'facts'],
    ['the question about more of the same', ask_again.replace('{name}', 'X').replace(/\{\w+\}/g, '2'), 'facts'],
    ['an order', order, 'order'],
    ['an order, with something left in the cart', `${order}\n\n${cart}`, 'order'],
    ['an order after a change', `${order}\n\n${change}`, 'order'],
    ['the last order', placed, 'facts'],
    ['the last order on its way', lastOrder(texts.fulfilled), 'facts'],
    ['the last order at its goal', lastOrder(texts.delivered), 'facts'],
    ['the last order given back', lastOrder(texts.cancelled), 'facts'],
    ['the last order and an empty cart', `${placed}\n\n${empty}`, 'facts'],
    ['the last order before a change', `${placed}\n\n${change}`, 'cartChange'],
    ['that there is no order', texts.no_order, 'facts'],
    ['the address on file', nextAddress, 'facts'],
    ['that there is no address', texts.no_address, 'facts'],
    ['a change and the address', `${change}\n\n${nextAddress}`, 'cartChange'],
    ['an order and another address', `${order}\n\n${nextAddress}`, 'order'],
    ['the message of a checkout', `${texts.checkout}\n\n${cart}\n\n${question}`, 'facts'],
    ['the offer to add', texts.ask_add.replace('{quantity}', '2').replace('{name}', 'X'), 'facts'],
    ['the question how many', texts.ask_how_many.replace('{name}', 'X'), 'facts'],
    ['the question about several, some of them in the cart', texts.ask_add_more.replace(/\{\w+\}/g, '1 × X, 1 × Y'), 'facts'],
    ['the question how many of each', texts.ask_how_many_each.replace('{names}', 'X, Y'), 'facts'],
    ['the question which', texts.ask_which.replace('{names}', 'X, Y'), 'facts'],
    ['the question which of all', texts.ask_which_any, 'facts'],
    ['the question for another address', texts.ask_new_address, 'facts'],
  ])('knows %s', (_, text, expected) => {
    expect(shopReport(text)).toBe(expected);
  });

  it.each([
    ['with words of the agent', `${change}\n\nAnything else?`],
    ['of an order with words of the agent', `${order}\n\nThank you!`],
    ['with words of the agent between the facts and the question', `${change}\n\nGood.\n\n${question}`],
    ['with words of the agent first', `Sure.\n\n${change}`],
    ['of the agent that speaks of a change', change.split('\n')[0]],
    ['with words of the agent below the last order', `${placed}\n\nAnything else?`],
    ['of an order that lacks an amount', order.replace(/\n[^\n]+: \$44\.99/, '')],
    ['without a text', ''],
    ['of the agent that offers something without its number', texts.ask_add.replace('{quantity}', 'it and 1').replace('{name}', 'X')],
  ])('takes a message %s for an answer', (_, text) => {
    expect(shopReport(text)).toBeUndefined();
  });
});

it.each([
  'Shall I add 1 × A, 1 × B and 1 × C to your cart?',
  'Shall I add 2 × A and 12 × B to your cart?',
  'Adiciono 2 × A ao seu carrinho?',
  '¿Agrego 12 × A y 3 × B a tu carrito?',
  'You already have 2 × A. Shall I add 1 more × A and 1 × B to your cart?',
  'You already have 2 × A and 1 × B. Shall I add 1 more × A and 2 more × B to your cart?',
  'Você já tem 2 × A e 1 × B. Adiciono mais 1 × A e mais 2 × B ao seu carrinho?',
  'Ya tienes 2 × A y 1 × B. ¿Agrego 1 × A más y 2 × B más a tu carrito?',
  'A and B: how many of each would you like?',
  'Adiciono 1 × A e 1 × B ao seu carrinho?',
  'Você já tem 2 × A. Adiciono mais 1 × A e 1 × B ao seu carrinho?',
  'A e B: quantas unidades de cada produto você quer?',
  '¿Agrego 1 × A y 1 × B a tu carrito?',
  'Ya tienes 2 × A. ¿Agrego 1 × A más y 1 × B a tu carrito?',
  'A y B: ¿cuántas unidades quieres de cada producto?',
])('knows the question about several products: %s', (question) => {
  expect(shopReport(`A: $1.00\nB: $2.00\n\n${question}`)).toBe('facts');
  expect(shopReport(`They are good.\n\n${question}`)).toBeUndefined();
});

it.each([
  ['en', 'how many would you like?'],
  ['pt-BR', 'quantas unidades você quer?'],
  ['es', '¿cuántas unidades quieres?'],
])('knows the question how many in %s, whatever marks the name has', (_, words) => {
  for (const name of ['Wireless Mouse Pro', 'Cable: 2 m', 'The "Pro" Mouse']) {
    expect(shopReport(`${name}: ${words}`), name).toBe('facts');
    expect(shopReport(`${name}: $29.99\n\n${name}: ${words}`), name).toBe('facts');
    expect(shopReport(`It is good.\n\n${name}: ${words}`), name).toBeUndefined();
  }
});

// Without Node's types: with them, the page's own code could use Node unnoticed.
type Files = { readFileSync: (path: string, encoding: 'utf8') => string };
async function ofServer(path: string): Promise<string> {
  const { readFileSync } = await vi.importActual<Files>('node:fs');
  return readFileSync(`../falkor-chat/server/${path}`, 'utf8');
}
/** Python's neighbouring strings, which are one, without the `f` before them. */
const joined = (code: string) =>
  [...code.matchAll(/"([^"]*)"/g)].map(([, part]) => part).join('').replaceAll('\\n', '\n');

it("has the server's sentences", async () => {
  const source = await ofServer('falkorchat/shop_replies.py');
  for (const [language, sentences] of Object.entries(SHOP_SENTENCES)) {
    const block = source.split(`    "${language}": {\n`)[1].split('\n    },\n')[0];
    const onServer = Object.fromEntries(
      [...block.matchAll(/"(\w+)": ((?:"[^"]*"\s*)+)/g)].map(([, key, text]) => [key, joined(text)]),
    );
    expect(onServer).toMatchObject(sentences);
  }
});

// The server's own tests hold its messages against these texts. Whoever changes the form of
// a line there has to change them, and then this test asks for `shopFacts.ts`.
describe("the form of the server's messages, from its own tests,", () => {
  it.each(Object.keys(SHOP_SENTENCES))('is known: cart and questions in %s', async (language) => {
    const source = await ofServer('tests/test_shop_replies.py');
    const expected = (name: string) => {
      const dict = source.split(`\n${name} = {\n`)[1].split('\n}\n')[0];
      return joined(new RegExp(`"${language}": ((?:"[^"]*",?\\s*?(?:\\n {10,})?)+)`).exec(dict)![1]);
    };
    const cart = expected('CART_BLOCK');
    expect(cart.split('\n')).toHaveLength(7);
    for (const text of [cart, expected('ASK_ORDER'), expected('ASK_ADDRESS'), expected('EMPTY_TEXT')]) {
      expect(shopReport(text), text).toBe('facts');
    }
  });

  it('is known: change, receipt and list', async () => {
    const source = await ofServer('tests/test_shop_turn.py');
    const cart = joined(/\nCART_MOUSE = \(([^)]*)\)/.exec(source)![1]);
    const change = /f"(Added [^"{]*)\{CART_MOUSE\}/.exec(source)![1].replaceAll('\\n', '\n');
    expect(shopReport(change + cart)).toBe('cartChange');
    const thanks = /\nTHANKS = "([^"]*)"/.exec(source)![1];
    const receipt = joined(/"Order placed:\\n- [\s\S]*?\{ADDRESS\}[^"]*"/.exec(source)![0]);
    expect(receipt).toContain('{THANKS}');
    expect(shopReport(receipt.replace('{THANKS}', thanks))).toBe('order');
    const list = /\nUNDER_100_LIST = """([^"]*)"""/.exec(source)![1];
    expect(list.split('\n').length).toBeGreaterThan(5);
    expect(shopReport(list)).toBe('facts');
  });
});
