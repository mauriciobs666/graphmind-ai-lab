// A shop server in memory, for unit and browser tests: every `/shop/api` route a
// visitor's page calls, with the answers of `falkor-chat`'s `storefront_api.py`.
// `tests/e2e/live-shop.spec.ts` sends the same requests to a real server and
// compares the answers, so a change there shows here.
import type { Catalogue } from '../api/catalogue.ts';
import type { Language } from './catalogueFile.ts';

export interface ShopRequest {
  method: string;
  /** Without the query. */
  path: string;
  query: URLSearchParams;
  authorization: string | null;
  body: unknown;
}

export interface ShopAnswer {
  status: number;
  body: unknown;
}

interface Message {
  msgId: string;
  text: string;
  role: 'user' | 'assistant';
  createdAt: number;
  authorId: string;
}

export interface FakeOrder {
  orderId: string;
  status: 'placed' | 'fulfilled' | 'delivered' | 'cancelled';
  placedAt: number;
  updatedAt: number;
  lines: Array<{
    productId: string;
    name: string;
    unitPrice: number;
    quantity: number;
    lineTotal: number;
  }>;
  subtotal: number;
  shipping: number;
  total: number;
}

export interface FakeVisitor {
  participantId: string;
  token: string;
  displayName: string;
  language: string;
  visit: string;
  /** Pieces by `productId`. */
  cart: Map<string, number>;
  /** The `opId`s counted in this visit. */
  counted: Set<string>;
  address: string | null;
  /** The one placed last. */
  order: FakeOrder | null;
  messages: Message[];
  turn: 'idle' | 'queued' | 'thinking';
  /** Turns ahead of a queued one. */
  queuePosition: number;
  /** The last turn ended without an answer. */
  hasFailed: boolean;
}

const LANGUAGES: readonly string[] = ['en', 'pt-BR', 'es'] satisfies Language[];
/** The shop's own words, as in `falkor-chat`'s `shop_replies.py`. */
const TEXTS: Record<string, Record<string, string>> = {
  en: {
    cart: 'Your cart:',
    subtotal: 'Subtotal',
    shipping: 'Shipping',
    free: 'free',
    total: 'Total',
    empty: 'Your cart is empty.',
    address: 'Delivery address: {address}',
    askOrder: 'Shall I place this order?',
    each: '({price} each)',
    toFree: 'Missing for free shipping: {amount}',
    checkout: "Let's complete your order.",
    askAddress: 'What is your delivery address? I will place the order once I have it.',
  },
  'pt-BR': {
    cart: 'Seu carrinho:',
    subtotal: 'Subtotal',
    shipping: 'Frete',
    free: 'grátis',
    total: 'Total',
    empty: 'Seu carrinho está vazio.',
    address: 'Endereço de entrega: {address}',
    askOrder: 'Posso finalizar este pedido?',
    each: '({price} cada)',
    toFree: 'Falta para o frete grátis: {amount}',
    checkout: 'Vamos concluir o seu pedido.',
    askAddress: 'Qual é o seu endereço de entrega? Faço o pedido assim que você me informar.',
  },
  es: {
    cart: 'Tu carrito:',
    subtotal: 'Subtotal',
    shipping: 'Envío',
    free: 'gratis',
    total: 'Total',
    empty: 'Tu carrito está vacío.',
    address: 'Dirección de entrega: {address}',
    askOrder: '¿Confirmo este pedido?',
    each: '({price} cada uno)',
    toFree: 'Falta para el envío gratis: {amount}',
    checkout: 'Vamos a completar tu pedido.',
    askAddress: '¿Cuál es tu dirección de entrega? Haré el pedido en cuanto la tenga.',
  },
};
const TRANSITIONS = {
  fulfill: { from: 'placed', to: 'fulfilled' },
  deliver: { from: 'fulfilled', to: 'delivered' },
  cancel: { from: 'placed', to: 'cancelled' },
} as const;
const START = 1_798_000_000_000;

/** What a message gets that meets the visitor's own reset, which only two requests at
 * the same moment can bring about. For `intercept`. */
export const VISIT_RESET: ShopAnswer = {
  status: 409,
  body: { error: 'visit_reset', detail: 'a reset ended the conversation' },
};

const refused = (status: number, error: string, more: object = {}): ShopAnswer => ({
  status,
  body: { error, ...more },
});
const invalid = (field: string) => refused(422, 'validation_failed', { field });
const ok = (body: unknown): ShopAnswer => ({ status: 200, body });
const cents = (amount: number) => Math.round(amount * 100) / 100;
const money = (amount: number) =>
  `$${amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

export class FakeShop {
  visitors: FakeVisitor[] = [];
  /** Requests this shop has no route for. */
  readonly unexpected: string[] = [];
  /** With it, a message starts a turn, which lasts until `reply` or `fail`. Without it,
   * a turn is over at once and says nothing, as on a server without a model. */
  hasAgent = false;
  private count = 0;
  private readonly catalogue: (language: string) => Catalogue;

  constructor(catalogue: (language: string) => Catalogue) {
    this.catalogue = catalogue;
  }

  join(displayName: string, language: string, known: Partial<FakeVisitor> = {}): FakeVisitor {
    const id = this.next();
    const visitor: FakeVisitor = {
      participantId: `p-${id}`,
      token: `tok-${id}`,
      displayName,
      language,
      visit: `visit${id}`,
      cart: new Map(),
      counted: new Set(),
      address: null,
      order: null,
      messages: [],
      turn: 'idle',
      queuePosition: 0,
      hasFailed: false,
      ...known,
    };
    this.visitors.push(visitor);
    return visitor;
  }

  /** The visitor's own reset: the same visitor, in a new conversation. */
  reset(visitor: FakeVisitor): void {
    visitor.visit = `visit${this.next()}`;
    visitor.cart.clear();
    visitor.counted.clear();
    visitor.address = null;
    visitor.order = null;
    visitor.messages = [];
    visitor.turn = 'idle';
    visitor.hasFailed = false;
  }

  /** What the agent does after the visitor's "yes": the cart becomes the order. */
  placeOrder(visitor: FakeVisitor): FakeOrder {
    const id = this.next();
    const { items, ...totals } = this.cartOf(visitor);
    visitor.order = {
      orderId: `order-${id}`,
      status: 'placed',
      placedAt: START + id,
      updatedAt: START + id,
      lines: items.map(({ price, ...line }) => ({ ...line, unitPrice: price })),
      ...totals,
    };
    visitor.cart.clear();
    return visitor.order;
  }

  /** The agent's answer, and the end of its turn. */
  reply(visitor: FakeVisitor, text: string): Message {
    visitor.turn = 'idle';
    return this.say(visitor, 'assistant', text);
  }

  /** The turn ends without an answer. */
  fail(visitor: FakeVisitor): void {
    visitor.turn = 'idle';
    visitor.hasFailed = true;
  }

  /** The presenter's "Reset everyone". */
  resetEveryone(): void {
    this.visitors = [];
  }

  say(visitor: FakeVisitor, role: Message['role'], text: string): Message {
    const id = this.next();
    const message: Message = {
      msgId: `m-${id}`,
      text,
      role,
      createdAt: START + id,
      authorId: role === 'user' ? visitor.participantId : 'assistant',
    };
    visitor.messages.push(message);
    return message;
  }

  answer(request: ShopRequest): ShopAnswer {
    const { method, path, query, authorization } = request;
    const body = (request.body ?? {}) as Record<string, unknown>;
    const route = `${method} ${path.replace('/shop/api', '')}`;

    if (route === 'GET /health') {
      return ok({ status: 'ok', storefrontEnabled: true, locales: LANGUAGES });
    }
    if (route === 'GET /catalog') {
      const language = query.get('language') ?? '';
      return LANGUAGES.includes(language) ? ok(this.catalogue(language)) : invalid('language');
    }
    if (route === 'POST /session') {
      const displayName = String(body.displayName ?? '');
      if (!displayName.trim() || displayName.length > 60) return invalid('displayName');
      if (!LANGUAGES.includes(String(body.language))) return invalid('language');
      const { participantId, token, language, visit } = this.join(displayName, String(body.language));
      return ok({ participantId, token, displayName, language, visit });
    }

    const visitor = this.visitors.find(
      ({ participantId, token }) => authorization === `Bearer ${participantId}.${token}`,
    );
    const isLocked = visitor?.messages.some(({ role }) => role === 'user') ?? false;
    const handlers: Record<string, (who: FakeVisitor) => ShopAnswer> = {
      'GET /state': (who) =>
        ok({
          profile: { name: who.displayName, deliveryAddress: who.address },
          cart: this.cartOf(who),
          order: who.order,
          turn: {
            state: who.turn,
            queuePosition: who.turn === 'queued' ? who.queuePosition : 0,
            lastTurn: who.hasFailed ? 'failed' : null,
          },
          language: who.language,
          languageLocked: isLocked,
          visit: who.visit,
        }),
      'GET /messages': (who) => {
        const since = Number(query.get('since') ?? 0);
        const limit = Number(query.get('limit') ?? 50);
        if (!Number.isInteger(since) || since < 0) return invalid('since');
        if (limit < 1 || limit > 200) return invalid('limit');
        // The oldest ones, as the real server does.
        const page = who.messages.filter(({ createdAt }) => createdAt > since).slice(0, limit);
        return ok(
          page.map((message) => ({
            ...message,
            authorType: [message.role === 'user' ? 'User' : 'Agent'],
            isMention: false,
            threadId: `th-${who.visit}`,
            displayName: message.role === 'user' ? who.displayName : 'Assistant',
          })),
        );
      },
      'POST /messages': (who) => {
        const text = String(body.text ?? '');
        if (!text.trim() || text.length > 2000 || text.includes('\0')) return invalid('text');
        if (who.turn !== 'idle') return refused(409, 'turn_in_progress', { detail: '' });
        who.hasFailed = false;
        if (this.hasAgent) who.turn = 'thinking';
        return ok({ ...this.posted(who, this.say(who, 'user', text)), quotedId: null });
      },
      'POST /cart': (who) => this.click(who, body),
      'PUT /language': (who) => {
        const language = String(body.language ?? '');
        if (!LANGUAGES.includes(language)) return invalid('language');
        if (who.turn !== 'idle') return refused(409, 'turn_in_progress', { detail: '' });
        if (isLocked) return refused(409, 'language_locked', { detail: '', language: who.language });
        who.language = language;
        // The opener is translated in its place.
        if (who.messages.length > 0) who.messages[0].text = this.opener(who);
        return ok({ language, languageLocked: false });
      },
      'POST /checkout': (who) => {
        if (who.turn !== 'idle') return refused(409, 'turn_in_progress', { detail: '' });
        if (who.cart.size === 0) return refused(409, 'cart_empty', { detail: '' });
        who.hasFailed = false;
        const text = this.opener(who);
        const opener = isLocked ? undefined : who.messages[0];
        if (opener) opener.text = text;
        // Asked twice without a change, the shop says it once.
        const last = who.messages.at(-1);
        const said = last?.role === 'assistant' && last.text === text ? last : undefined;
        return ok(this.posted(who, opener ?? said ?? this.say(who, 'assistant', text)));
      },
      'POST /order/advance': (who) => {
        if (!/^[A-Za-z0-9-]{1,64}$/.test(String(body.orderId ?? ''))) return invalid('orderId');
        const change = TRANSITIONS[body.transition as keyof typeof TRANSITIONS];
        if (!change) return invalid('transition');
        const { order } = who;
        if (!order) return refused(404, 'no_current_order', { detail: '' });
        if (order.orderId !== body.orderId) return refused(409, 'order_not_current', { detail: '' });
        if (order.status !== change.from) {
          return refused(409, 'order_transition_refused', { detail: '', status: order.status });
        }
        who.order = { ...order, status: change.to, updatedAt: START + this.next() };
        return ok({ orderId: order.orderId, status: change.to });
      },
      'POST /reset': (who) => {
        this.reset(who);
        return ok({ threadId: `th-${who.visit}`, language: who.language });
      },
    };
    const handler = handlers[route];
    if (!handler) {
      this.unexpected.push(`${method} ${path}`);
      return refused(500, 'unexpected_in_test');
    }
    return visitor ? handler(visitor) : refused(401, 'invalid_token', { detail: '' });
  }

  private next(): number {
    this.count += 1;
    return this.count;
  }

  /** What the shop says at checkout. */
  private opener(who: FakeVisitor): string {
    const { items, subtotal, shipping, total } = this.cartOf(who);
    const texts = TEXTS[who.language];
    if (items.length === 0) return texts.empty;
    const missing = this.catalogue(who.language).policies.freeShippingFrom - subtotal;
    const each = (price: number) => ` ${texts.each.replace('{price}', money(price))}`;
    return [
      texts.checkout,
      '',
      texts.cart,
      ...items.map(
        ({ quantity, name, price, lineTotal }) =>
          `- ${quantity} × ${name}: ${money(lineTotal)}${quantity > 1 ? each(price) : ''}`,
      ),
      `${texts.subtotal}: ${money(subtotal)}`,
      `${texts.shipping}: ${shipping > 0 ? money(shipping) : texts.free}`,
      `${texts.total}: ${money(total)}`,
      ...(shipping > 0 ? [texts.toFree.replace('{amount}', money(missing))] : []),
      '',
      ...(who.address
        ? [texts.address.replace('{address}', who.address), texts.askOrder]
        : [texts.askAddress]),
    ].join('\n');
  }

  private posted(who: FakeVisitor, { msgId, text, role, createdAt, authorId }: Message) {
    const mentions = role === 'user' ? ['assistant'] : [];
    return { msgId, threadId: `th-${who.visit}`, authorId, text, role, createdAt, mentions };
  }

  private click(who: FakeVisitor, body: Record<string, unknown>): ShopAnswer {
    const { opId, visit, productId, op, quantity } = body;
    if (!/^[A-Za-z0-9-]{1,64}$/.test(String(opId ?? ''))) return invalid('opId');
    if (!/^[A-Za-z0-9]{1,64}$/.test(String(visit ?? ''))) return invalid('visit');
    if (!/^[A-Za-z0-9_-]{1,100}$/.test(String(productId ?? ''))) return invalid('productId');
    if (op !== 'add' && op !== 'remove') return invalid('op');
    const isCount = Number.isInteger(quantity) && Number(quantity) >= 1 && Number(quantity) <= 20;
    if (quantity !== undefined && quantity !== null && !isCount) return invalid('quantity');
    if (visit !== who.visit) return refused(409, 'visit_reset', { detail: '' });
    const id = String(productId);
    if (!this.catalogue('en').products.some((product) => product.productId === id)) {
      return refused(404, 'unknown_product', { detail: '' });
    }
    const applied = !who.counted.has(String(opId));
    if (applied) {
      who.counted.add(String(opId));
      const before = who.cart.get(id) ?? 0;
      const change = Number(quantity ?? (op === 'add' ? 1 : before));
      const after = op === 'add' ? before + change : before - change;
      if (after > 0) who.cart.set(id, after);
      else who.cart.delete(id);
    }
    return ok({ applied, ...this.cartOf(who) });
  }

  private cartOf(who: FakeVisitor) {
    const { products, policies } = this.catalogue('en');
    const items = [...who.cart].map(([productId, quantity]) => {
      const product = products.find((entry) => entry.productId === productId);
      const { name, price } = product ?? { name: productId, price: 1 };
      return { productId, name, price, quantity, lineTotal: cents(price * quantity) };
    });
    const subtotal = cents(items.reduce((sum, { lineTotal }) => sum + lineTotal, 0));
    const isFree = items.length === 0 || subtotal >= policies.freeShippingFrom;
    const shipping = isFree ? 0 : policies.shippingCharge;
    return { items, subtotal, shipping, total: cents(subtotal + shipping) };
  }
}
