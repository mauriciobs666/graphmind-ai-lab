// The providers around the router. `StoreLayout` and `PresenterLayout` are routes
// (`./routes.tsx`), not wrappers here: only inside the router can they use its hooks.
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { RouterProvider } from 'react-router-dom';
import { I18nProvider } from './i18n/Provider';
import { router } from './routes';
import { SessionProvider } from './session/SessionContext';

const queryClient = new QueryClient();

function App() {
  return (
    <I18nProvider>
      <QueryClientProvider client={queryClient}>
        <SessionProvider>
          <RouterProvider router={router} />
        </SessionProvider>
      </QueryClientProvider>
    </I18nProvider>
  );
}

export default App;
