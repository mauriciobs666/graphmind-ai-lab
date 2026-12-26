// The storefront's layout route: header, page, footer, and the chat beside
// them. `routes.tsx` renders it once around every storefront page, so what it
// holds survives navigation.
import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { Outlet, ScrollRestoration, useLocation } from 'react-router-dom';
import { categoriesOf, useCatalogue } from '../api/catalogue';
import { useShopState } from '../api/hooks';
import { useLocale } from '../i18n/useLocale';
import '../styles/synthwire.css';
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

function StoreShell() {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const { isOpen } = useChatDock();
  const chatToggleRef = useRef<HTMLButtonElement>(null);
  const catalogue = useCatalogue(locale);
  const state = useShopState();
  // On a phone the open chat covers the page, so nothing behind it may be reached.
  const isPhone = useMediaQuery(PHONE_QUERY);
  const isPageCovered = isPhone && isOpen;
  useFocusPageHeading();

  const cartCount = (state.data?.cart.items ?? []).reduce((sum, item) => sum + item.quantity, 0);

  return (
    <div className="sw">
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
        <ChatDock toggleRef={chatToggleRef}>
          <p className="body">{t('store.chat.placeholder')}</p>
        </ChatDock>
      </div>
      <ScrollRestoration />
    </div>
  );
}

export function StoreLayout() {
  return (
    <ChatDockProvider>
      <StoreShell />
    </ChatDockProvider>
  );
}
