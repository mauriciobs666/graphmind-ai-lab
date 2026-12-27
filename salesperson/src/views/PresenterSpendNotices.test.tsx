// The spending notices on the presenter page (docs/plans/cyber-storefront.md
// §3.9, U0b; FR-19/AC-20). Most tests render the whole page over a small fake of
// the two spending routes, which keeps its own open notices as the server does.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, configure, render, screen, waitFor, within } from '@testing-library/react';
import userEvent, { type UserEvent } from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { PresenterSpendResponse, SpendNotice } from '../api/endpoints';
import { queryKeys } from '../api/hooks';
import i18n from '../i18n/config';
import en from '../locales/en.json';
import { SessionProvider } from '../session/SessionContext';
import { loadPresenterSession, savePresenterSession } from '../session/storage';
import { PresenterRoster } from './PresenterRoster';

// Generous, so a busy machine does not fail a test that only waits.
const WAIT = { timeout: 6_000 };
configure({ asyncUtilTimeout: WAIT.timeout });
vi.setConfig({ testTimeout: 30_000 });

const STEP_5: SpendNotice = { id: '5', total: 5.01, at: 1_000, calls: null };
const STEP_10: SpendNotice = { id: '10', total: 10.02, at: 2_000, calls: null };
const UNKNOWN: SpendNotice = { id: 'unknown:3000', total: 10.02, at: 3_000, calls: 2 };

const TEXT_5 = "The shop's paid calls have passed US$5. Total so far: US$10.03.";
const TEXT_10 = "The shop's paid calls have passed US$10. Total so far: US$10.03.";
const TEXT_10_PLUS_2 =
  "The shop's paid calls have passed US$10. Total so far: US$10.03, plus 2 calls of unknown cost.";
const TEXT_UNKNOWN =
  "2 of the shop's paid calls have an unknown cost. Known total so far: US$10.03.";

const STEP_TEXT = en.presenter.spend.step;

function jsonResponse(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

function spendBody(over: Partial<PresenterSpendResponse> = {}): PresenterSpendResponse {
  return { counting: true, total: 10.03, unknownCalls: 0, notices: [], ...over };
}

/** `state` is what the server would answer now; a test changes it at will. */
function startServer(initial: PresenterSpendResponse) {
  const server = {
    state: initial,
    ackIds: [] as string[],
    reads: 0,
    onRead: null as ((init?: RequestInit) => Promise<Response>) | null,
    onAck: null as ((id: string) => Promise<Response>) | null,
    clear(id: string) {
      const notices = server.state.notices.filter((notice) => notice.id !== id);
      server.state = { ...server.state, notices };
      return jsonResponse(200, server.state);
    },
  };
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/shop/api/presenter/participants') {
        return jsonResponse(200, [
          { participantId: 'p-1', displayName: 'Ada', language: 'en', joinedAt: 1 },
        ]);
      }
      if (path === '/shop/api/presenter/spend') {
        server.reads += 1;
        return server.onRead ? server.onRead(init) : jsonResponse(200, server.state);
      }
      if (path === '/shop/api/presenter/spend/ack' && init?.method === 'POST') {
        const { id } = JSON.parse(String(init.body)) as { id: string };
        server.ackIds.push(id);
        return server.onAck ? server.onAck(id) : server.clear(id);
      }
      throw new Error(`unexpected request: ${path}`);
    }),
  );
  return server;
}

function renderPage() {
  const client = new QueryClient();
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <SessionProvider>
          <PresenterRoster />
        </SessionProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
  return {
    user: userEvent.setup(),
    /** The next poll, without waiting for its timer. What it changes on the
     * page still needs a `waitFor`: the query cache tells React a tick later. */
    poll: () => client.refetchQueries({ queryKey: queryKeys.presenterSpend('ptok-1') }),
  };
}

/** One visible notice, by its exact text. */
async function findNotice(text: string): Promise<HTMLElement> {
  const paragraph = await screen.findByText(text, { selector: 'li p' });
  return paragraph.closest('li') as HTMLElement;
}
const queryNotice = (text: string) => screen.queryByText(text, { selector: 'li p' });
const dismissButton = (notice: HTMLElement) => within(notice).getByRole('button');

/** The component's clock runs ahead of the real one by this much. */
let ahead = 0;
/** A click made after the notices have been in place long enough. */
async function click(user: UserEvent, element: HTMLElement) {
  ahead += 1_000;
  await user.click(element);
}
/** Stops the component's clock, a second on, so that a busy machine cannot use
 * up the wait a test is about; the returned function moves it to `ms` later. */
function stopClock() {
  // Whole milliseconds: for some fractions `(x + 1000) - x` is a little under 1000.
  const stopped = Math.ceil(performance.now()) + 1_000;
  const setTo = (ms: number) =>
    vi.mocked(performance.now).mockImplementation(() => stopped + ms);
  setTo(0);
  return setTo;
}
const heading = () => screen.getByRole('heading', { name: 'Participants' });

beforeEach(() => {
  window.localStorage.clear();
  savePresenterSession({ token: 'ptok-1' });
  ahead = 0;
  const now = performance.now.bind(performance);
  vi.spyOn(performance, 'now').mockImplementation(() => now() + ahead);
});

afterEach(async () => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  await i18n.changeLanguage('en');
});

describe('what is shown', () => {
  it('shows nothing about spending while there is nothing to tell', async () => {
    const server = startServer(spendBody());
    renderPage();
    expect(await screen.findByText('Ada')).toBeInTheDocument();
    await waitFor(() => expect(server.reads).toBe(1));
    expect(screen.queryByRole('region', { name: 'Shop spending' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Dismiss' })).not.toBeInTheDocument();
  });

  it('shows every open step with the total now, not the total when the step was reached', async () => {
    startServer(spendBody({ notices: [STEP_5, STEP_10] }));
    renderPage();
    expect(await findNotice(TEXT_5)).toBeInTheDocument();
    expect(await findNotice(TEXT_10)).toBeInTheDocument();
    expect(screen.queryByText(/5\.01|10\.02/)).not.toBeInTheDocument();
  });

  it('shows a step that is not a whole number of dollars', async () => {
    startServer(spendBody({ total: 2.61, notices: [{ ...STEP_5, id: '2.5' }] }));
    renderPage();
    expect(
      await findNotice("The shop's paid calls have passed US$2.50. Total so far: US$2.61."),
    ).toBeInTheDocument();
  });

  it('adds the calls of unknown cost to a step, one or more', async () => {
    const server = startServer(spendBody({ unknownCalls: 2, notices: [STEP_10] }));
    const { poll } = renderPage();
    expect(await findNotice(TEXT_10_PLUS_2)).toBeInTheDocument();
    server.state = spendBody({ unknownCalls: 1, notices: [STEP_10] });
    await poll();
    expect(
      await findNotice(TEXT_10.replace('10.03.', '10.03, plus 1 call of unknown cost.')),
    ).toBeInTheDocument();
  });

  it('shows the notice about unknown costs alone, counting the calls not dismissed yet', async () => {
    startServer(spendBody({ total: 0.004, unknownCalls: 5, notices: [UNKNOWN] }));
    renderPage();
    expect(
      await findNotice(TEXT_UNKNOWN.replace('US$10.03', 'less than US$0.01')),
    ).toBeInTheDocument();
    expect(screen.getAllByRole('button', { name: 'Dismiss' })).toHaveLength(1);
    expect(screen.queryByText(/have passed/)).not.toBeInTheDocument();
  });

  it('says that calls are not being counted, beside the open notices, until they are again', async () => {
    const message = /are not being counted right now/;
    const server = startServer(spendBody({ counting: false, notices: [STEP_10] }));
    const { poll } = renderPage();
    const region = await screen.findByRole('region', { name: 'Shop spending' });
    expect(within(region).getByText(message)).toBeInTheDocument();
    expect(await findNotice(TEXT_10)).toBeInTheDocument();
    server.state = spendBody({ notices: [STEP_10] });
    await poll();
    await waitFor(() => expect(within(region).queryByText(message)).not.toBeInTheDocument());
  });

  it('says so when the server cannot use its record at all', async () => {
    const server = startServer(
      spendBody({ counting: false, total: null, unknownCalls: null }),
    );
    const { poll } = renderPage();
    const region = await screen.findByRole('region', { name: 'Shop spending' });
    expect(within(region).getByText(/are not being counted right now/)).toBeInTheDocument();
    // Unreadable, with no call lost so far.
    server.state = spendBody({ total: null, unknownCalls: null });
    await poll();
    expect(await within(region).findByText(/spending record can't be read/)).toBeInTheDocument();
    expect(within(region).queryByText(/US\$/)).not.toBeInTheDocument();
  });

  it.each([
    ['pt-BR', 'As chamadas pagas da loja passaram de US$ 10. Total até agora: US$ 10,03, mais 2 chamadas de custo desconhecido.', 'Dispensar'],
    ['es', 'Las llamadas de pago de la tienda han superado los 10 US$. Total hasta ahora: 10,03 US$, más 2 llamadas de coste desconocido.', 'Descartar'],
  ])('speaks %s', async (locale, text, button) => {
    startServer(spendBody({ unknownCalls: 2, notices: [STEP_10] }));
    await i18n.changeLanguage(locale);
    renderPage();
    expect(dismissButton(await findNotice(text))).toHaveAccessibleName(button);
  });

  // The answer carries no text to show, only numbers for our own sentences. So
  // this puts the markup in a sentence, and in the unknown notice's `id`.
  it('writes a notice as text, never as markup', async () => {
    const step = i18n.t('presenter.spend.step', { step: 'US$10', total: 'US$10.03' });
    i18n.addResource('en', 'translation', 'presenter.spend.step', `${step}<img alt="planted">`);
    try {
      startServer(spendBody({ notices: [STEP_10, { ...UNKNOWN, id: 'unknown:<img src=x>' }] }));
      renderPage();
      expect(await findNotice(`${TEXT_10}<img alt="planted">`)).toBeInTheDocument();
      expect(await findNotice(TEXT_UNKNOWN)).toBeInTheDocument();
      expect(document.querySelector('img')).toBeNull();
    } finally {
      i18n.addResource('en', 'translation', 'presenter.spend.step', STEP_TEXT);
    }
  });
});

describe('dismissing', () => {
  it('sends the id that was shown, shows that it is under way, and removes only that notice', async () => {
    const server = startServer(spendBody({ notices: [STEP_5, STEP_10, UNKNOWN] }));
    let answer = () => {};
    server.onAck = (id) =>
      new Promise((resolve) => {
        answer = () => resolve(server.clear(id));
      });
    const { user } = renderPage();
    const notice = await findNotice(TEXT_10);
    await click(user, dismissButton(notice));

    expect(dismissButton(notice)).toHaveAccessibleName('Dismissing…');
    expect(dismissButton(notice)).toHaveAttribute('aria-disabled', 'true');
    expect(dismissButton(await findNotice(TEXT_5))).toHaveAccessibleName('Dismiss');
    await click(user, dismissButton(notice)); // a second click sends nothing
    expect(server.ackIds).toEqual(['10']);

    await act(async () => answer());
    await waitFor(() => expect(queryNotice(TEXT_10)).not.toBeInTheDocument());
    expect(queryNotice(TEXT_5)).toBeInTheDocument();

    const unknown = await findNotice(TEXT_UNKNOWN);
    await click(user, dismissButton(unknown));
    await act(async () => answer());
    await waitFor(() => expect(queryNotice(TEXT_UNKNOWN)).not.toBeInTheDocument());
    expect(server.ackIds).toEqual(['10', 'unknown:3000']);
  });

  it.each([0, 900])(
    'a second click, %i ms after the next notice took the place, does not dismiss it',
    async (late) => {
      const server = startServer(spendBody({ notices: [STEP_5, STEP_10] }));
      const { user } = renderPage();
      const next = await findNotice(TEXT_10);
      const first = dismissButton(await findNotice(TEXT_5));
      const setClock = stopClock();
      await user.click(first);
      await waitFor(() => expect(queryNotice(TEXT_5)).not.toBeInTheDocument());

      setClock(late);
      await user.click(dismissButton(next));
      expect(server.ackIds).toEqual(['5']);
      expect(next).toBeInTheDocument();

      setClock(1_000);
      await user.click(dismissButton(next));
      await waitFor(() => expect(next).not.toBeInTheDocument());
      expect(server.ackIds).toEqual(['5', '10']);
    },
  );

  it('a click just after a new notice moved the others does nothing; a key press still works', async () => {
    const server = startServer(spendBody({ notices: [UNKNOWN] }));
    const { user, poll } = renderPage();
    const button = dismissButton(await findNotice(TEXT_UNKNOWN));
    server.state = spendBody({ notices: [STEP_10, UNKNOWN] });
    stopClock();
    await poll();
    await findNotice(TEXT_10);

    await user.click(button);
    expect(server.ackIds).toEqual([]);
    act(() => button.focus());
    await user.keyboard('{Enter}');
    await waitFor(() => expect(server.ackIds).toEqual([UNKNOWN.id]));
  });

  it.each([
    ['calls are not being counted', /are not being counted/, async () => jsonResponse(200, spendBody({ counting: false, notices: [STEP_10] }))],
    ['the notices could not be read', /Couldn't load/, async () => jsonResponse(500, null)],
  ])('a click just after a message appeared above the notices does nothing: %s', async (_name, message, read) => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    const { user, poll } = renderPage();
    const button = dismissButton(await findNotice(TEXT_10));
    const setClock = stopClock();
    server.onRead = read;
    await poll();
    await screen.findByText(message, { selector: 'section > p' });

    await user.click(button);
    expect(server.ackIds).toEqual([]);
    setClock(1_000);
    await user.click(button);
    await waitFor(() => expect(server.ackIds).toEqual(['10']));
  });

  it('a click just after only the total changed counts', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    const { user, poll } = renderPage();
    const button = dismissButton(await findNotice(TEXT_10));
    stopClock();
    server.state = spendBody({ total: 11.5, notices: [STEP_10] });
    await poll();
    await findNotice(TEXT_10.replace('10.03', '11.50'));

    await user.click(button);
    await waitFor(() => expect(server.ackIds).toEqual(['10']));
  });

  it('a dismissed notice is still dismissed after a reload', async () => {
    startServer(spendBody({ notices: [STEP_5, STEP_10] }));
    const { user } = renderPage();
    await click(user, dismissButton(await findNotice(TEXT_10)));
    await waitFor(() => expect(queryNotice(TEXT_10)).not.toBeInTheDocument());

    cleanup(); // the page and its cache are gone; only the server remembers
    renderPage();
    expect(await findNotice(TEXT_5)).toBeInTheDocument();
    expect(queryNotice(TEXT_10)).not.toBeInTheDocument();
  });

  it.each([
    ['the record cannot be written', async () => jsonResponse(503, { error: 'spend_record_unavailable' })],
    ['the id is refused', async () => jsonResponse(422, { error: 'validation_failed', field: 'id' })],
    ['the connection fails', async () => Promise.reject(new TypeError('Failed to fetch'))],
  ])('a failed dismissal keeps the notice and says so: %s', async (_name, fail) => {
    const server = startServer(spendBody({ notices: [STEP_5, STEP_10] }));
    server.onAck = fail;
    const { user } = renderPage();
    const notice = await findNotice(TEXT_10);
    server.onRead = () => new Promise(() => {}); // no read may put back what the page took away
    await click(user, dismissButton(notice));

    expect(await within(notice).findByRole('alert')).toHaveTextContent(
      "This notice couldn't be dismissed, so it stays here. Please try again.",
    );
    expect(screen.getAllByRole('alert')).toHaveLength(1); // the other notice has no error
    expect(notice).toBeInTheDocument();
    expect(dismissButton(notice)).toHaveFocus();

    server.onAck = null;
    await user.keyboard('{Enter}');
    await waitFor(() => expect(notice).not.toBeInTheDocument());
  });

  it('a dismissal whose answer was lost disappears once the record says so', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    server.onAck = async (id) => {
      server.clear(id);
      return jsonResponse(504, null);
    };
    const { user } = renderPage();
    await click(user, dismissButton(await findNotice(TEXT_10)));
    await waitFor(() => expect(queryNotice(TEXT_10)).not.toBeInTheDocument());
    expect(server.ackIds).toEqual(['10']);
  });

  it('an answer to an earlier poll does not bring a dismissed notice back', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    const { user, poll } = renderPage();
    const notice = await findNotice(TEXT_10);

    const stale = jsonResponse(200, server.state);
    let answerPoll = () => {};
    server.onRead = () =>
      new Promise((resolve) => {
        answerPoll = () => resolve(stale);
      });
    const polling = poll();
    await waitFor(() => expect(server.reads).toBe(2));
    await click(user, dismissButton(notice));
    await waitFor(() => expect(notice).not.toBeInTheDocument());

    server.onRead = () => new Promise(() => {}); // no later poll to hide a wrong answer
    await act(async () => {
      answerPoll();
      await polling;
      await new Promise((resolve) => setTimeout(resolve, 50));
    });
    expect(queryNotice(TEXT_10)).not.toBeInTheDocument();
  });

  it('two dismissals in a row are sent one after the other', async () => {
    const server = startServer(spendBody({ notices: [STEP_5, STEP_10] }));
    const answers: (() => void)[] = [];
    server.onAck = (id) =>
      new Promise((resolve) => {
        answers.push(() => resolve(server.clear(id)));
      });
    const { user } = renderPage();
    await click(user, dismissButton(await findNotice(TEXT_5)));
    await click(user, dismissButton(await findNotice(TEXT_10)));
    expect(server.ackIds).toEqual(['5']);
    await act(async () => answers[0]());
    await waitFor(() => expect(server.ackIds).toEqual(['5', '10']));
    await act(async () => answers[1]());
    await waitFor(() => expect(queryNotice(TEXT_10)).not.toBeInTheDocument());
    expect(queryNotice(TEXT_5)).not.toBeInTheDocument();
  });
});

describe('while the page is open', () => {
  it('a new notice appears by itself, on the page’s polling interval', async () => {
    const server = startServer(spendBody({ total: 9.99 }));
    renderPage();
    await waitFor(() => expect(server.reads).toBe(1));
    server.state = spendBody({ notices: [STEP_10] });
    expect(await findNotice(TEXT_10)).toBeInTheDocument();
  });

  it('a poll keeps the focus, also when another unknown call changes the notice’s id', async () => {
    const server = startServer(spendBody({ unknownCalls: 2, notices: [UNKNOWN] }));
    const { user, poll } = renderPage();
    const button = dismissButton(await findNotice(TEXT_UNKNOWN));
    act(() => button.focus());

    server.state = spendBody({
      unknownCalls: 3,
      notices: [{ ...UNKNOWN, id: 'unknown:4000', at: 4_000, calls: 3 }],
    });
    await poll();
    expect(await findNotice(TEXT_UNKNOWN.replace('2 of', '3 of'))).toContainElement(button);
    expect(button).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(server.ackIds).toEqual(['unknown:4000']);
  });

  it('announces a notice once, not again when its total changes, and what follows', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    const { user, poll } = renderPage();
    await findNotice(TEXT_10);
    const status = screen.getByRole('status');
    expect(status).toHaveTextContent(TEXT_10);
    const said: string[] = [];
    const observer = new MutationObserver(() => said.push(status.textContent ?? ''));
    observer.observe(status, { childList: true, characterData: true, subtree: true });

    server.state = spendBody({ total: 11.5, notices: [STEP_10] });
    await poll();
    const notice = await findNotice(TEXT_10.replace('10.03', '11.50'));
    expect(said).toEqual([]);

    await click(user, dismissButton(notice));
    await waitFor(() => expect(said).toEqual(['Notice closed.']));

    server.state = spendBody({ counting: false });
    await poll();
    await waitFor(() => expect(said).toHaveLength(2));
    await poll();
    expect(said).toHaveLength(2);
    expect(said[1]).toMatch(/are not being counted/);
    observer.disconnect();
  });
});

it('does not say a notice was closed when the record becomes unreadable', async () => {
  const server = startServer(spendBody({ notices: [STEP_10] }));
  const { poll } = renderPage();
  const notice = await findNotice(TEXT_10);
  server.state = spendBody({ total: null, unknownCalls: null });
  await poll();
  await waitFor(() => expect(notice).not.toBeInTheDocument());
  expect(screen.getByRole('status')).toHaveTextContent(/^The shop's spending record can't be read/);
});

describe('keyboard and focus', () => {
  it('works by keyboard alone; the focus goes to the next notice, the one before, then the heading', async () => {
    startServer(spendBody({ notices: [STEP_5, STEP_10, UNKNOWN] }));
    const { user } = renderPage();
    const [five, ten, unknown] = [
      await findNotice(TEXT_5),
      await findNotice(TEXT_10),
      await findNotice(TEXT_UNKNOWN),
    ];
    expect(dismissButton(ten)).toHaveAccessibleDescription(TEXT_10);

    await user.tab();
    await user.tab();
    expect(dismissButton(ten)).toHaveFocus();
    await user.keyboard('{Enter}');
    await waitFor(() => expect(unknown).toHaveFocus());
    await user.keyboard('{Enter}'); // on the notice itself: dismisses nothing
    expect(unknown).toBeInTheDocument();

    await user.tab();
    await user.keyboard(' ');
    await waitFor(() => expect(five).toHaveFocus());
    await user.tab();
    await user.keyboard('{Enter}');
    await waitFor(() => expect(heading()).toHaveFocus());
  });

  it('leaves the focus alone if it has moved on, or if the notice was dismissed elsewhere', async () => {
    const server = startServer(spendBody({ notices: [STEP_5, STEP_10] }));
    const { user, poll } = renderPage();
    const notice = await findNotice(TEXT_10);
    const reset = screen.getByRole('button', { name: 'Reset everyone' });
    let answer = () => {};
    server.onAck = (id) =>
      new Promise((resolve) => {
        answer = () => resolve(server.clear(id));
      });
    await click(user, dismissButton(notice));
    act(() => reset.focus());
    await act(async () => answer());
    await waitFor(() => expect(notice).not.toBeInTheDocument());
    expect(reset).toHaveFocus();

    server.clear('5');
    await poll();
    await waitFor(() => expect(queryNotice(TEXT_5)).not.toBeInTheDocument());
    expect(reset).toHaveFocus();
  });
});

describe('when the spending route fails', () => {
  const quiet = "Couldn't load the shop's spending warnings. Retrying automatically…";

  it.each([
    ['an error', async () => jsonResponse(500, { error: 'boom' })],
    ['an older server', async () => jsonResponse(404, { detail: 'Not Found' })],
    ['a dead connection', async () => Promise.reject(new TypeError('Failed to fetch'))],
    ['an answer of another shape', async () => jsonResponse(200, [])],
    ['an empty answer', async () => jsonResponse(200, null)],
    ['an empty notice', async () => jsonResponse(200, { ...spendBody(), notices: [null] })],
    ['no total', async () => jsonResponse(200, { ...spendBody({ notices: [STEP_10] }), total: undefined })],
    ['no count of unknown calls', async () => jsonResponse(200, { ...spendBody({ notices: [STEP_10] }), unknownCalls: undefined })],
    ['a notice without calls', async () => jsonResponse(200, spendBody({ notices: [{ ...STEP_10, calls: undefined } as unknown as SpendNotice] }))],
    ['a step that is no amount', async () => jsonResponse(200, spendBody({ notices: [{ ...STEP_10, id: 'ten' }] }))],
    ['no word on counting', async () => jsonResponse(200, { ...spendBody({ notices: [STEP_10] }), counting: undefined })],
  ])('%s leaves the rest of the page working and is said quietly', async (_name, read) => {
    const server = startServer(spendBody());
    server.onRead = read;
    renderPage();
    expect(await screen.findByText(quiet)).toBeInTheDocument();
    expect(await screen.findByText('Ada')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reset everyone' })).toBeEnabled();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(screen.queryByText(/US\$|presenter\.spend/)).not.toBeInTheDocument();
  });

  it('keeps the notices it already has, and recovers', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    const { poll } = renderPage();
    const notice = await findNotice(TEXT_10);
    server.onRead = async () => jsonResponse(503, null);
    await poll();
    expect(await screen.findByText(quiet)).toBeInTheDocument();
    expect(notice).toBeInTheDocument();
    server.onRead = null;
    await poll();
    await waitFor(() => expect(screen.queryByText(quiet)).not.toBeInTheDocument());
  });

  it('a session that ended is noticed by the read alone', async () => {
    const server = startServer(spendBody());
    server.onRead = async () => jsonResponse(401, { error: 'presenter_session_gone' });
    renderPage();
    await waitFor(() => expect(loadPresenterSession()).toBeNull());
  });

  it('a session that ended is noticed when dismissing', async () => {
    const server = startServer(spendBody({ notices: [STEP_10] }));
    server.onAck = async () => jsonResponse(401, { error: 'presenter_session_gone' });
    const { user } = renderPage();
    await click(user, dismissButton(await findNotice(TEXT_10)));
    await waitFor(() => expect(loadPresenterSession()).toBeNull());
  });
});
