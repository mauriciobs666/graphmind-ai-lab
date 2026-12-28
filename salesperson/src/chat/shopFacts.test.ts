import { describe, expect, it, vi } from 'vitest';
import { SHOP_SENTENCES, shopReport } from './shopFacts';

type Language = keyof typeof SHOP_SENTENCES;

// As the server wrote them to the thread, when its model fell silent after a change.
const MESSAGES: Record<Language, { change: string; order: string; cart: string; question: string }> = {
  en: {
    change:
      'Added 1 × Wireless Mouse Pro\n\nYour cart:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99',
    order:
      'Order placed:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nShipping: $15.00\nTotal: $44.99\nDelivery address: 12 Elm Street, Springfield, IL 62704',
    cart: 'Your cart:\n- 2 × Mechanical Keyboard K200: $179.98\nSubtotal: $179.98\nShipping: free\nTotal: $179.98',
    question: 'Delivery address: 12 Elm Street\nShall I place this order?',
  },
  'pt-BR': {
    change:
      'Adicionado: 1 × Wireless Mouse Pro\n\nSeu carrinho:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99',
    order:
      'Pedido feito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nFrete: $15.00\nTotal: $44.99\nEndereço de entrega: Rua das Flores, 12',
    cart: 'Seu carrinho:\n- 2 × Mechanical Keyboard K200: $1,179.98\nSubtotal: $1,179.98\nFrete: grátis\nTotal: $1,179.98',
    question: 'Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.',
  },
  es: {
    change:
      'Agregado: 1 × Wireless Mouse Pro\n\nTu carrito:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99',
    order:
      'Pedido realizado:\n- 1 × Wireless Mouse Pro: $29.99\nSubtotal: $29.99\nEnvío: $15.00\nTotal: $44.99\nDirección de entrega: Calle Mayor 12',
    cart: 'Tu carrito:\n- 2 × Mechanical Keyboard K200: $179.98\nSubtotal: $179.98\nEnvío: gratis\nTotal: $179.98',
    question: '¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.',
  },
};

describe.each(Object.keys(MESSAGES) as Language[])('in %s', (language) => {
  const { change, order, cart, question } = MESSAGES[language];
  const { empty, cleared, removed_line, removed, ask_again } = SHOP_SENTENCES[language];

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
  ])('knows %s', (_, text, expected) => {
    expect(shopReport(text)).toBe(expected);
  });

  it.each([
    ['with words of the agent', `${change}\n\nAnything else?`],
    ['of an order with words of the agent', `${order}\n\nThank you!`],
    ['with words of the agent between the facts and the question', `${change}\n\nGood.\n\n${question}`],
    ['with words of the agent first', `Sure.\n\n${change}`],
    ['of the agent that speaks of a change', change.split('\n')[0]],
    ['without a text', ''],
  ])('takes a message %s for an answer', (_, text) => {
    expect(shopReport(text)).toBeUndefined();
  });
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
    expect(cart.split('\n')).toHaveLength(6);
    for (const text of [cart, expected('ASK_ORDER'), expected('ASK_ADDRESS'), expected('EMPTY_TEXT')]) {
      expect(shopReport(text), text).toBe('facts');
    }
  });

  it('is known: change, receipt and list', async () => {
    const source = await ofServer('tests/test_shop_turn.py');
    const cart = joined(/\nCART_MOUSE = \(([^)]*)\)/.exec(source)![1]);
    const change = /f"(Added [^"{]*)\{CART_MOUSE\}/.exec(source)![1].replaceAll('\\n', '\n');
    expect(shopReport(change + cart)).toBe('cartChange');
    const receipt = joined(/"Order placed:\\n- [\s\S]*?\{ADDRESS\}[^"]*"/.exec(source)![0]);
    // The agent's words come after the blank line.
    expect(shopReport(receipt.split('\n\n')[0])).toBe('order');
    const list = /\nUNDER_100_LIST = """([^"]*)"""/.exec(source)![1];
    expect(list.split('\n').length).toBeGreaterThan(5);
    expect(shopReport(list)).toBe('facts');
  });
});
