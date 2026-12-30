import { afterEach, describe, expect, it, vi } from 'vitest';
import { FakeShop } from '../testing/fakeShop';
import { catalogueIn, serveShop } from '../testing/shop';
import { ApiError } from './client';
import { changeCart, checkout, getMessages, putLanguage } from './endpoints';

afterEach(() => vi.unstubAllGlobals());

function start() {
  const shop = new FakeShop(catalogueIn);
  const visitor = shop.join('Ada', 'es');
  const requests = serveShop(shop);
  return { shop, visitor, requests, auth: `Bearer ${visitor.participantId}.${visitor.token}` };
}

describe('reading the conversation', () => {
  it.each([0, 1, 50, 51, 200, 201, 450])('brings all of %i messages, in order and once', async (count) => {
    const { auth, shop, visitor } = start();
    for (let i = 0; i < count; i += 1) shop.say(visitor, 'user', `message ${i}`);
    const texts = (await getMessages(auth)).map(({ text }) => text);
    expect(texts).toEqual(Array.from({ length: count }, (_, i) => `message ${i}`));
  });

  it('misses none where a page ends between two of the same millisecond', async () => {
    const { auth, shop, visitor } = start();
    for (let i = 0; i < 202; i += 1) shop.say(visitor, 'user', `message ${i}`);
    visitor.messages[200].createdAt = visitor.messages[199].createdAt;
    expect(await getMessages(auth)).toHaveLength(202);
  });

  it('has the new text of an opener that a change of language rewrote', async () => {
    const { auth, visitor } = start();
    const click = { opId: 'op-1', visit: visitor.visit, productId: 'mouse', op: 'add' as const };
    expect(await changeCart(auth, click)).toMatchObject({ applied: true, total: 25 });
    const opener = await checkout(auth);
    expect(opener.text).toMatch(/^Vamos a completar tu pedido\.\n\nTu carrito/);
    expect(await putLanguage(auth, 'pt-BR')).toEqual({ language: 'pt-BR', languageLocked: false });
    const [message, ...others] = await getMessages(auth);
    expect(others).toEqual([]);
    expect(message).toMatchObject({ msgId: opener.msgId, createdAt: opener.createdAt });
    expect(message.text).toMatch(/^Vamos concluir o seu pedido\.\n\nSeu carrinho/);
  });
});

it('an answer that starts and never ends counts as not answered', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (_: string, { signal }: RequestInit) => ({
      ok: true,
      status: 200,
      text: () =>
        new Promise((_, reject) =>
          signal!.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError'))),
        ),
    })),
  );
  const click = { opId: 'op-1', visit: 'visit1', productId: 'mouse', op: 'add' as const };
  const error = await changeCart('Bearer x', click, { timeoutMs: 20 }).catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(ApiError);
  expect(error).toMatchObject({ status: 504, isTimeout: true });
});
