// GAL-I01-D0008: the language step after a visitor's own reset, driven
// through the old shop's route tree, which the app no longer mounts, and
// App.tsx's provider order. Only `fetch` is stubbed. The stub answers per credential
// and keeps serving the old participant's data to the old credential, so a
// chat that still used the old credential or its cache would show it.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent, { type UserEvent } from '@testing-library/user-event';
import { RouterProvider, createBrowserRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import i18n from '../i18n/config';
import { I18nProvider } from '../i18n/Provider';
import { LayoutShell } from '../layout/Shell';
import { APP_PATHS } from '../routePaths';
import { SessionProvider } from '../session/SessionContext';
import { loadParticipantSession, saveParticipantSession } from '../session/storage';
import { ParticipantRoute } from './JoinScreen';

const router = createBrowserRouter(
  [
    {
      element: <LayoutShell />,
      children: [{ path: APP_PATHS.participant, element: <ParticipantRoute /> }],
    },
  ],
  { basename: '/shop' },
);

const WAIT = { timeout: 10_000 };
const TEST_TIMEOUT_MS = 60_000;

const OLD = { participantId: 'p-old', token: 'tok-old', displayName: 'Ada', language: 'pt-BR' };
const OLD_AUTH = 'Bearer p-old.tok-old';
const OLD_MESSAGE = 'Please add the mouse to my cart';
const OLD_PRODUCT = 'Wireless Mouse Pro';

interface Shopper {
  name: string;
  language: unknown;
  messages: unknown[];
  cart: { items: unknown[]; total: number };
  order: unknown;
}

function json(status: number, body: unknown): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

/** The slice of the storefront server these tests reach. */
function startServer() {
  const shoppers = new Map<string, Shopper>([
    [
      OLD_AUTH,
      {
        name: OLD.displayName,
        language: OLD.language,
        messages: [
          {
            msgId: 'm-old',
            threadId: 't-old',
            authorId: 'p-old',
            text: OLD_MESSAGE,
            role: 'user',
            createdAt: 1,
            mentions: [],
          },
        ],
        cart: {
          items: [{ productId: 'mouse', name: OLD_PRODUCT, quantity: 1, price: 50 }],
          total: 50,
        },
        order: { orderId: 'o-old', status: 'placed', lines: [], total: 50 },
      },
    ],
  ]);
  const joinBodies: Array<Record<string, unknown>> = [];
  /** Answers for the next join calls, ahead of the normal rule. */
  const joinFailures: Array<() => Promise<Response>> = [];
  let minted = 0;
  /** While set, `/messages` and `/state` do not answer a new participant. */
  let newReadsHeld: Promise<void> | null = null;

  function join(body: Record<string, unknown>): Response {
    // `JoinIn._nonblank`, storefront_api.py.
    if (typeof body.displayName !== 'string' || body.displayName.trim() === '') {
      return json(422, { error: 'validation_failed', field: 'displayName' });
    }
    minted += 1;
    const participantId = `p-new-${minted}`;
    const token = `tok-new-${minted}`;
    shoppers.set(`Bearer ${participantId}.${token}`, {
      name: body.displayName,
      language: body.language,
      messages: [],
      cart: { items: [], total: 0 },
      order: null,
    });
    return json(200, {
      participantId,
      token,
      displayName: body.displayName,
      language: body.language,
      visit: 'visit1',
    });
  }

  const fetchStub = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const path = String(input).split('?')[0];
    if (path === '/shop/api/health') {
      return json(200, { status: 'ok', storefrontEnabled: true, locales: ['en', 'pt-BR', 'es'] });
    }
    if (path === '/shop/api/session') {
      const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
      joinBodies.push(body);
      const failure = joinFailures.shift();
      return failure ? failure() : join(body);
    }
    const auth = new Headers(init?.headers).get('Authorization') ?? '';
    const shopper = shoppers.get(auth);
    if (!shopper) return json(401, { error: 'invalid_token' });
    if (path === '/shop/api/reset') return json(200, { threadId: 't-2', language: OLD.language });
    if (auth !== OLD_AUTH) await newReadsHeld;
    if (path === '/shop/api/messages') return json(200, shopper.messages);
    if (path === '/shop/api/state') {
      return json(200, {
        profile: { name: shopper.name, deliveryAddress: null },
        cart: shopper.cart,
        order: shopper.order,
        turn: { state: 'idle', queuePosition: 0, lastTurn: null },
        language: shopper.language,
        languageLocked: shopper.messages.length > 0,
        visit: `visit-of-${shopper.name}`,
      });
    }
    throw new Error(`unexpected request: ${path}`);
  };
  vi.stubGlobal('fetch', vi.fn(fetchStub));

  return {
    joinBodies,
    failNextJoin: (answer: () => Promise<Response>) => joinFailures.push(answer),
    /** Holds a new participant's reads; the returned function releases them. */
    holdNewReads: () => {
      let release = () => {};
      newReadsHeld = new Promise<void>((resolve) => {
        release = resolve;
      });
      return release;
    },
    /** What a presenter's "Reset everyone" does to every credential. */
    resetEveryone: () => shoppers.clear(),
  };
}

async function renderApp(): Promise<UserEvent> {
  await act(async () => {
    await router.navigate(APP_PATHS.participant);
  });
  render(
    <I18nProvider>
      <QueryClientProvider client={new QueryClient()}>
        <SessionProvider>
          <RouterProvider router={router} />
        </SessionProvider>
      </QueryClientProvider>
    </I18nProvider>,
  );
  return userEvent.setup();
}

async function openSheet(user: UserEvent, sheet: 'cart' | 'order' | 'profile') {
  await user.click(screen.getByRole('button', { name: i18n.t(`layout.header.icon.${sheet}`) }));
  return within(await screen.findByRole('dialog', undefined, WAIT));
}

async function closeSheet(user: UserEvent) {
  await user.keyboard('{Escape}');
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument(), WAIT);
}

/** Saved session -> chat -> profile sheet -> reset -> the language step. */
async function reachLanguageStep(): Promise<UserEvent> {
  saveParticipantSession(OLD);
  const user = await renderApp();
  expect(await screen.findByText(OLD_MESSAGE, undefined, WAIT)).toBeInTheDocument();
  const profile = await openSheet(user, 'profile');
  await user.click(profile.getByRole('button', { name: 'Reset my session' }));
  await user.click(profile.getByRole('button', { name: 'Yes, reset' }));
  await screen.findByRole('heading', { name: 'Choose your language' }, WAIT);
  await screen.findByRole('option', { name: 'Español' }, WAIT);
  return user;
}

const continueButton = () => screen.getByRole('button', { name: 'Continue' });

beforeEach(() => {
  window.localStorage.clear();
});

afterEach(async () => {
  cleanup();
  vi.unstubAllGlobals();
  await i18n.changeLanguage('en');
});

describe('the language step after a visitor resets their own session', () => {
  it(
    'Continue rejoins with the stored name and the chosen language, into an empty chat',
    async () => {
      const server = startServer();
      const user = await reachLanguageStep();
      expect(screen.getByRole('combobox')).toHaveValue('pt-BR');
      const releaseNewReads = server.holdNewReads();

      await user.selectOptions(screen.getByRole('combobox'), 'es');
      await user.click(continueButton());

      await waitFor(() => expect(server.joinBodies).toHaveLength(1), WAIT);
      expect(server.joinBodies[0]).toEqual({ displayName: 'Ada', language: 'es' });

      await waitFor(() => expect(loadParticipantSession()).toEqual({
        participantId: 'p-new-1',
        token: 'tok-new-1',
        displayName: 'Ada',
        language: 'es',
      }), WAIT);

      // Nothing has answered the new participant yet, so any old data on
      // screen here would come from the cache.
      expect(screen.queryByText(OLD_MESSAGE)).not.toBeInTheDocument();
      const cart = await openSheet(user, 'cart');
      expect(cart.getByText(i18n.t('cart.loading'))).toBeInTheDocument();
      expect(cart.queryByText(OLD_PRODUCT)).not.toBeInTheDocument();

      releaseNewReads();
      expect(await cart.findByText(i18n.t('cart.empty'), undefined, WAIT)).toBeInTheDocument();
      await closeSheet(user);
      expect(await screen.findByText(/^Te damos la bienvenida a Synthwire, Ada/, undefined, WAIT)).toBeInTheDocument();
      const order = await openSheet(user, 'order');
      expect(await order.findByText(i18n.t('order.empty'), undefined, WAIT)).toBeInTheDocument();
      await closeSheet(user);
      const profile = await openSheet(user, 'profile');
      expect(await profile.findByText('Ada', undefined, WAIT)).toBeInTheDocument();
      expect(screen.queryByText(OLD_MESSAGE)).not.toBeInTheDocument();
    },
    TEST_TIMEOUT_MS,
  );

  it.each<[string, () => Promise<Response>]>([
    [
      '422 on displayName',
      async () => json(422, { error: 'validation_failed', field: 'displayName' }),
    ],
    ['422 on language', async () => json(422, { error: 'validation_failed', field: 'language' })],
    ['503', async () => json(503, { error: 'demo_not_seeded' })],
    ['504', async () => json(504, null)],
    ['500', async () => json(500, { error: 'boom' })],
    ['a rejected fetch', () => Promise.reject(new TypeError('Failed to fetch'))],
  ])(
    'shows one alert when joining fails with %s, and Continue works again',
    async (_name, answer) => {
      const server = startServer();
      const user = await reachLanguageStep();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      await user.selectOptions(screen.getByRole('combobox'), 'es');
      server.failNextJoin(answer);
      await user.click(continueButton());

      // `findByRole` also fails on a second alert.
      const alert = await screen.findByRole('alert', undefined, WAIT);
      expect(alert).toBeVisible();
      expect(alert).toHaveTextContent(/again/i);
      expect(continueButton()).toBeEnabled();

      await user.click(continueButton());
      expect(await screen.findByText(/^Te damos la bienvenida a Synthwire, Ada/, undefined, WAIT)).toBeInTheDocument();
      expect(server.joinBodies).toEqual([
        { displayName: 'Ada', language: 'es' },
        { displayName: 'Ada', language: 'es' },
      ]);
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    },
    TEST_TIMEOUT_MS,
  );

  it(
    'becomes the ordinary join form when "Reset everyone" ends the session meanwhile',
    async () => {
      const server = startServer();
      const user = await reachLanguageStep();

      // Nothing polls on the step itself; an open sheet does.
      server.resetEveryone();
      await openSheet(user, 'cart');
      await waitFor(() => expect(loadParticipantSession()).toBeNull(), WAIT);
      await closeSheet(user);

      const name = await screen.findByRole('textbox', { name: /your name/i }, WAIT);
      expect(screen.getByRole('heading', { name: 'Welcome to the store' })).toBeInTheDocument();
      expect(screen.queryByRole('button', { name: 'Continue' })).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Join' })).toBeDisabled();

      await user.type(name, 'Grace');
      await user.click(screen.getByRole('button', { name: 'Join' }));
      expect(
        await screen.findByText(/ Synthwire, Grace\. /, undefined, WAIT),
      ).toBeInTheDocument();
      expect(server.joinBodies).toEqual([{ displayName: 'Grace', language: 'pt-BR' }]);
    },
    TEST_TIMEOUT_MS,
  );
});

describe('the ordinary first join', () => {
  it(
    'asks for a name and posts the typed name, trimmed, with the chosen language',
    async () => {
      const server = startServer();
      const user = await renderApp();
      expect(screen.getByRole('heading', { name: 'Welcome to the store' })).toBeInTheDocument();
      await screen.findByRole('option', { name: 'Español' }, WAIT);

      await user.type(screen.getByRole('textbox', { name: /your name/i }), '  Grace ');
      await user.selectOptions(screen.getByRole('combobox'), 'es');
      await user.click(screen.getByRole('button', { name: 'Join' }));

      expect(await screen.findByText(/^Te damos la bienvenida a Synthwire, Grace/, undefined, WAIT)).toBeInTheDocument();
      expect(server.joinBodies).toEqual([{ displayName: 'Grace', language: 'es' }]);
    },
    TEST_TIMEOUT_MS,
  );

  it(
    'shows a 422 on displayName inside the name field, with no alert',
    async () => {
      const server = startServer();
      const user = await renderApp();
      server.failNextJoin(async () =>
        json(422, { error: 'validation_failed', field: 'displayName' }),
      );
      await user.type(screen.getByRole('textbox', { name: /your name/i }), 'Grace');
      await user.click(screen.getByRole('button', { name: 'Join' }));

      expect(await screen.findByText('Please enter a name.', undefined, WAIT)).toBeInTheDocument();
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    },
    TEST_TIMEOUT_MS,
  );
});
