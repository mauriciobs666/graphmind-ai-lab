// The storefront's header: name, categories, language, chat, order, profile and
// cart. On a phone the categories, order and profile move into the menu, and the
// chat button to the corner of the screen (`StoreLayout`).
// `StoreLayout` supplies the data; only the language menu looks after itself.
import { type FocusEvent, type KeyboardEvent, type RefObject, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Link, useLocation, useSearchParams } from 'react-router-dom';
import type { CatalogueCategory } from '../api/catalogue';
import { APP_PATHS, productsPath } from '../routePaths';
import { SHOP_NAME } from '../shop';
import { ChatToggle } from './ChatToggle';
import { LanguageMenu } from './LanguageMenu';
import { Wordmark } from './Wordmark';
import { CartIcon, OrderIcon, ProfileIcon } from './icons';
import { PHONE_QUERY, useMediaQuery } from './useMediaQuery';

export interface StoreHeaderProps {
  /** The categories linked beside "All gear", already translated. */
  categories: readonly Pick<CatalogueCategory, 'category' | 'label'>[];
  /** Pieces in the cart, not lines. */
  cartCount: number;
  chatToggleRef: RefObject<HTMLButtonElement | null>;
  /** While the phone's full-screen chat covers the header. */
  inert?: boolean;
}

export function StoreHeader({ categories, cartCount, chatToggleRef, inert }: StoreHeaderProps) {
  const { t } = useTranslation();
  const { pathname, key: locationKey } = useLocation();
  const [params] = useSearchParams();
  const isPhone = useMediaQuery(PHONE_QUERY);
  // The menu is open on one location only, so following any link closes it.
  const [menuOpenAt, setMenuOpenAt] = useState<string | null>(null);
  // Forgotten at once elsewhere, or going back would open it again.
  if (menuOpenAt !== null && menuOpenAt !== locationKey) setMenuOpenAt(null);
  const isMenuOpen = menuOpenAt === locationKey;
  const menuButtonRef = useRef<HTMLButtonElement>(null);

  const listCategory = pathname === APP_PATHS.products ? (params.get('cat') ?? '') : null;
  const current = (isCurrent: boolean) => (isCurrent ? 'page' : undefined);
  const visitorLinks = [
    { path: APP_PATHS.order, label: t('store.nav.order'), Icon: OrderIcon },
    { path: APP_PATHS.profile, label: t('store.nav.profile'), Icon: ProfileIcon },
  ];

  function handleKeyDown(event: KeyboardEvent) {
    if (event.key !== 'Escape' || !isMenuOpen) return;
    setMenuOpenAt(null);
    menuButtonRef.current?.focus();
  }

  /** Closes the menu when the focus goes on to the page, which it would cover. */
  function handleBlur(event: FocusEvent) {
    if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) {
      setMenuOpenAt(null);
    }
  }

  return (
    <header className="site-header" inert={inert} onKeyDown={handleKeyDown} onBlur={handleBlur}>
      <div className="container site-header__inner">
        <Link className="brand" to={APP_PATHS.home} aria-label={t('store.home', { shop: SHOP_NAME })}>
          <svg className="brand__mark" viewBox="0 0 32 32" width="28" height="28" aria-hidden="true">
            <path
              d="M4 22 12 8l5 9 4-6 7 11"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.6"
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            <circle cx="12" cy="8" r="2.4" fill="var(--magenta)" />
          </svg>
          <Wordmark />
        </Link>

        {/* Before the menu it opens, so Tab goes from the button into the menu. */}
        <button
          ref={menuButtonRef}
          type="button"
          className="menu-btn"
          aria-expanded={isMenuOpen}
          aria-controls="site-nav"
          aria-label={t('store.nav.menu')}
          onClick={() => setMenuOpenAt(isMenuOpen ? null : locationKey)}
        >
          <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true">
            <g fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
              <path className="menu-btn__open" d="M4 7h16M4 12h16M4 17h16" />
              <path className="menu-btn__close" d="M6 6l12 12M18 6 6 18" />
            </g>
          </svg>
        </button>

        <nav
          id="site-nav"
          className={isMenuOpen ? 'nav is-open' : 'nav'}
          aria-label={t('store.nav.label')}
          // The link chosen disappears with the menu. A new page then moves the
          // focus on to its heading; the same page with another filter does not.
          onClick={() => isMenuOpen && menuButtonRef.current?.focus()}
        >
          <ul role="list">
            <li>
              <Link to={productsPath()} aria-current={current(listCategory === '')}>
                {t('store.nav.all')}
              </Link>
            </li>
            {categories.map(({ category, label }) => (
              <li key={category}>
                <Link to={productsPath(category)} aria-current={current(listCategory === category)}>
                  {label}
                </Link>
              </li>
            ))}
            {isPhone &&
              visitorLinks.map(({ path, label }) => (
                <li key={path}>
                  <Link to={path} aria-current={current(pathname === path)}>
                    {label}
                  </Link>
                </li>
              ))}
          </ul>
        </nav>

        <div className="header-actions">
          <LanguageMenu />
          {!isPhone && <ChatToggle ref={chatToggleRef} className="icon-btn" />}
          {!isPhone &&
            visitorLinks.map(({ path, label, Icon }) => (
              <Link
                key={path}
                to={path}
                className="icon-btn icon-btn--square"
                aria-label={label}
                title={label}
                aria-current={current(pathname === path)}
              >
                <Icon className="icon" />
              </Link>
            ))}
          <Link
            to={APP_PATHS.cart}
            className="cart-link"
            aria-label={t('store.cart.label', { count: cartCount })}
            aria-current={current(pathname === APP_PATHS.cart)}
          >
            <CartIcon className="icon" />
            {!isPhone && <span>{t('store.cart.link')}</span>}
            {cartCount > 0 && <span className="cart-link__count">{cartCount}</span>}
          </Link>
        </div>
      </div>
    </header>
  );
}
