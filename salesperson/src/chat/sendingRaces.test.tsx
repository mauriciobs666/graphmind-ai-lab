// Whether a message whose answer was lost has arrived, when it reaches the shop between
// two requests of the check. Without the chat around it, so the check's requests are
// the only ones.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import { SessionProvider } from '../session/SessionContext';
import { FakeShop } from '../testing/fakeShop';
import { catalogueIn, serveShop } from '../testing/shop';
import { useSendMessage } from './useSendMessage';

vi.mock('../api/polling', () => ({ POLL_INTERVAL_MS: 20 }));
afterEach(() => vi.unstubAllGlobals());

it.each([1, 2, 3, 4])(
  'that arrives and is answered just after request %i of the check is never called lost',
  async (count) => {
    const shop = new FakeShop(catalogueIn);
    shop.hasAgent = true;
    const visitor = shop.join('Ada', 'en');
    const { participantId, token, displayName, language, visit } = visitor;
    const session = { participantId, token, displayName, language };
    let checks = 0;
    const requests = serveShop(shop, async (request, answer) => {
      if (request.method === 'POST') return { status: 504, body: null };
      checks += 1;
      const given = answer();
      if (checks === count) {
        shop.say(visitor, 'user', 'yes');
        shop.reply(visitor, 'Order placed');
      }
      return given;
    });
    const onArrived = vi.fn();
    const queryClient = new QueryClient();
    const { result } = renderHook(() => useSendMessage(session, undefined, onArrived), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          <SessionProvider>
            <MemoryRouter>{children}</MemoryRouter>
          </SessionProvider>
        </QueryClientProvider>
      ),
    });
    act(() => result.current.send('yes', { rows: [], visit, isSettled: false }));
    await waitFor(() => expect(result.current.outcome).toBeDefined());
    // After the last request of the check nothing can be known any more.
    expect(result.current.outcome).toBe(count < 4 ? 'sent' : 'lost');
    expect(onArrived).toHaveBeenCalledTimes(count < 4 ? 1 : 0);
    expect(requests.filter(({ method }) => method === 'POST')).toHaveLength(1);
  },
);
