// Every URL of the shop. The storefront pages share one `StoreLayout`, so the
// header, the cart count and the chat survive moving between them. The
// presenter page has a layout and a look of its own.
import { type RouteObject, createBrowserRouter } from 'react-router-dom';
import { PresenterLayout } from './layout/PresenterLayout';
import { StoreLayout } from './layout/StoreLayout';
import { CartPage } from './pages/CartPage';
import { HomePage } from './pages/HomePage';
import { NotFoundPage } from './pages/NotFoundPage';
import { OrderPage } from './pages/OrderPage';
import { ProductPage } from './pages/ProductPage';
import { ProductsPage } from './pages/ProductsPage';
import { ProfilePage } from './pages/ProfilePage';
import { APP_PATHS } from './routePaths';
import { useSession } from './session/SessionContext';
import { PresenterKeyScreen } from './views/PresenterKeyScreen';
import { PresenterRoster } from './views/PresenterRoster';

function PresenterRoute() {
  const { presenter } = useSession();
  return presenter ? <PresenterRoster /> : <PresenterKeyScreen />;
}

export const routes: RouteObject[] = [
  {
    element: <PresenterLayout />,
    children: [{ path: APP_PATHS.presenter, element: <PresenterRoute /> }],
  },
  {
    element: <StoreLayout />,
    children: [
      { path: APP_PATHS.home, element: <HomePage /> },
      { path: APP_PATHS.products, element: <ProductsPage /> },
      { path: APP_PATHS.product, element: <ProductPage /> },
      { path: APP_PATHS.cart, element: <CartPage /> },
      { path: APP_PATHS.order, element: <OrderPage /> },
      { path: APP_PATHS.profile, element: <ProfilePage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
];

export const router = createBrowserRouter(routes, { basename: '/shop' });
