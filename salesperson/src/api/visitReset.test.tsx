// What the visitor's own reset does to the clicks. A message that meets one is in
// `src/chat/Chat.test.tsx`.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { clickQueueOf } from '../cart/clickQueue';
import { SessionProvider } from '../session/SessionContext';
import { saveParticipantSession } from '../session/storage';
import { FakeShop } from '../testing/fakeShop';
import { catalogueIn, serveShop } from '../testing/shop';
import { useResetMine, useShopState } from './hooks';

// No poll comes to help: what is read again is read at once.
vi.mock('./polling', () => ({ POLL_INTERVAL_MS: 600_000 }));

beforeEach(() => window.localStorage.clear());
afterEach(() => vi.unstubAllGlobals());

function start() {
  const shop = new FakeShop(catalogueIn);
  const visitor = shop.join('Ada', 'en');
  const { participantId, token, displayName, language } = visitor;
  const session = { participantId, token, displayName, language };
  saveParticipantSession(session);
  const client = new QueryClient();
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>
      <SessionProvider>
        <MemoryRouter>{children}</MemoryRouter>
      </SessionProvider>
    </QueryClientProvider>
  );
  return { shop, visitor, session, queue: clickQueueOf(client), wrapper };
}

const isClick = ({ path }: { path: string }) => path === '/shop/api/cart';

it('the visitor\'s own reset drops the clicks before it is sent, and empties the cart shown', async () => {
  const { shop, visitor, session, queue, wrapper } = start();
  visitor.cart.set('mouse', 1);
  let isResetSent = false;
  const requests = serveShop(shop, (request) => {
    if (request.path === '/shop/api/reset') isResetSent = true;
    return isClick(request) && !isResetSent ? new Promise(() => {}) : undefined;
  });
  const { result } = renderHook(() => ({ reset: useResetMine(), state: useShopState() }), { wrapper });
  await waitFor(() => expect(result.current.state.data?.cart.items).toHaveLength(1));

  queue.add(session, { productId: 'mouse', op: 'add', quantity: 1 });
  queue.add(session, { productId: 'speaker', op: 'add', quantity: 1 });
  await waitFor(() => expect(requests.filter(isClick)).toHaveLength(1));
  act(() => result.current.reset.mutate());
  await waitFor(() => expect(result.current.state.data?.cart.items).toEqual([]));
  expect(queue.stateOf('mouse')).toBeUndefined();
  expect(queue.stateOf('speaker')).toBeUndefined();
  expect(requests.filter(isClick)).toHaveLength(1);
  expect(visitor.cart.size).toBe(0);
});
