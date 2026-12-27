// The storefront's layout route: header, page, footer, and the chat beside
// them. `routes.tsx` renders it once around every storefront page, so what it
// holds survives navigation.
import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { Outlet, ScrollRestoration, useLocation, useNavigate } from 'react-router-dom';
import { categoriesOf, useCatalogue } from '../api/catalogue';
import type { StateResponse } from '../api/endpoints';
import { useShopState } from '../api/hooks';
import { clickQueueOf } from '../cart/clickQueue';
import { Chat } from '../chat/Chat';
import { DEFAULT_LOCALE, isSupportedLocale } from '../i18n/config';
import { useLocale } from '../i18n/useLocale';
import { APP_PATHS } from '../routePaths';
import { useSession } from '../session/SessionContext';
import '../styles/synthwire.css';
import { VisitorProvider } from '../visitor/VisitorContext';
import { CHAT_DOCK_ID, ChatDock } from './ChatDock';
import { ChatDockProvider, useChatDock } from './ChatDockContext';
import { ChatToggle } from './ChatToggle';
import { StoreHeader } from './StoreHeader';
import { Wordmark } from './Wordmark';
import { PHONE_QUERY, useMediaQuery } from './useMediaQuery';

/** After moving to another page, puts the focus on its heading, so keyboard and
 * screen-reader users start there. Leaves it alone while it is in the chat. */
function useFocusPageHeading() {
  const { pathname } = useLocation();
  const shownPath = useRef(pathname);
  useEffect(() => {
    if (shownPath.current === pathname) return;
    shownPath.current = pathname;
    if (document.getElementById(CHAT_DOCK_ID)?.contains(document.activeElement)) return;
    const main = document.getElementById('main');
    const target = main?.querySelector<HTMLElement>('h1[tabindex]') ?? main;
    target?.focus({ preventScroll: true });
  }, [pathname]);
}

/** Does what a change on the server asks of the pages: another language, a reset,
 * the end of the session. All three can come from another tab or the presenter. */
function useFollowVisitor(state: StateResponse | undefined) {
  const { participant } = useSession();
  const { locale, setLocale } = useLocale();
  const navigate = useNavigate();
  const clicks = clickQueueOf(useQueryClient());

  const language = state?.language;
  useEffect(() => {
    if (isSupportedLocale(language) && language !== locale) setLocale(language);
  }, [language, locale, setLocale]);

  const visit = state?.visit;
  useEffect(() => {
    if (visit) clicks.endOtherVisits(visit);
  }, [visit, clicks]);

  const participantId = participant?.participantId;
  const lastId = useRef(participantId);
  useEffect(() => {
    const hadSession = lastId.current !== undefined && lastId.current !== participantId;
    lastId.current = participantId;
    if (!hadSession) return;
    clicks.dropAll();
    if (participantId !== undefined) return;
    // The next visitor of this browser starts like a new one (§3.4).
    setLocale(DEFAULT_LOCALE);
    navigate(APP_PATHS.home, { replace: true });
  }, [participantId, clicks, setLocale, navigate]);
}

function StoreShell() {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const { participant } = useSession();
  const { isOpen } = useChatDock();
  const chatToggleRef = useRef<HTMLButtonElement>(null);
  const catalogue = useCatalogue(locale);
  const state = useShopState();
  // On a phone the open chat covers the page, so nothing behind it may be reached.
  const isPhone = useMediaQuery(PHONE_QUERY);
  const isPageCovered = isPhone && isOpen;
  useFocusPageHeading();
  useFollowVisitor(state.data);

  const cartCount = (state.data?.cart.items ?? []).reduce((sum, item) => sum + item.quantity, 0);

  return (
    <>
      <a className="skip" href="#main" inert={isPageCovered}>
        {t('store.skip')}
      </a>
      <StoreHeader
        categories={categoriesOf(catalogue.data?.products ?? []).filter(({ count }) => count >= 2)}
        cartCount={cartCount}
        chatToggleRef={chatToggleRef}
        inert={isPageCovered}
      />
      <div className="sw__body">
        <div className="sw__page" inert={isPageCovered}>
          <main id="main" tabIndex={-1}>
            <Outlet />
          </main>
          <footer className="site-footer">
            <div className="container site-footer__inner">
              <p>
                <Wordmark small />
              </p>
              <p className="site-footer__note">{t('store.footer.note')}</p>
            </div>
          </footer>
        </div>
        {isPhone && (
          <ChatToggle ref={chatToggleRef} className="btn btn--primary chat-launcher" inert={isOpen} />
        )}
        <ChatDock toggleRef={chatToggleRef} isFullScreen={isPhone}>
          {participant && (
            <Chat key={participant.participantId} session={participant} isOpen={isOpen} />
          )}
        </ChatDock>
      </div>
      <ScrollRestoration />
    </>
  );
}

export function StoreLayout() {
  return (
    <div className="sw">
      <VisitorProvider>
        <ChatDockProvider>
          <StoreShell />
        </ChatDockProvider>
      </VisitorProvider>
    </div>
  );
}
