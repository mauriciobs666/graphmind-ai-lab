// The presenter page's layout route: the look it had while it shared the old
// shop's shell, with the shop's name, and with its four icons leading to the
// storefront's pages.
import type { ReactElement } from 'react';
import { useTranslation } from 'react-i18next';
import { Link, Outlet } from 'react-router-dom';
import { APP_PATHS } from '../routePaths';
import { SHOP_NAME } from '../shop';
import { CartIcon, CatalogIcon, type IconProps, OrderIcon, ProfileIcon } from './icons';
import { usePageTitle } from './usePageTitle';

const LINKS: ReadonlyArray<{
  to: string;
  labelKey: string;
  Icon: (props: IconProps) => ReactElement;
}> = [
  { to: APP_PATHS.products, labelKey: 'layout.header.icon.catalog', Icon: CatalogIcon },
  { to: APP_PATHS.cart, labelKey: 'layout.header.icon.cart', Icon: CartIcon },
  { to: APP_PATHS.order, labelKey: 'layout.header.icon.order', Icon: OrderIcon },
  { to: APP_PATHS.profile, labelKey: 'layout.header.icon.profile', Icon: ProfileIcon },
];

export function PresenterLayout() {
  const { t } = useTranslation();
  usePageTitle(t('store.page.presenter'));

  return (
    <div className="flex min-h-svh flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-50">
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 pt-[env(safe-area-inset-top)] backdrop-blur supports-[backdrop-filter]:bg-white/70 dark:border-slate-800/80 dark:bg-slate-950/90 dark:supports-[backdrop-filter]:bg-slate-950/70">
        <div className="mx-auto flex h-14 max-w-lg items-center justify-between gap-2 px-3">
          <span className="truncate text-sm font-semibold tracking-tight text-slate-900 dark:text-slate-50">
            {SHOP_NAME}
          </span>
          <nav aria-label={t('layout.header.nav')} className="flex items-center gap-1">
            {LINKS.map(({ to, labelKey, Icon }) => (
              <Link
                key={to}
                to={to}
                aria-label={t(labelKey)}
                className="flex h-11 w-11 items-center justify-center rounded-full text-slate-600 transition hover:bg-slate-100 active:scale-95 dark:text-slate-300 dark:hover:bg-slate-800"
              >
                <Icon className="h-5 w-5" />
              </Link>
            ))}
          </nav>
        </div>
      </header>
      <div className="flex-1">
        <Outlet />
      </div>
    </div>
  );
}
