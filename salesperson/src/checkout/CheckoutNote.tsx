// What is going on with the checkout. In the chat, which the checkout opens; on the cart
// page while the chat is closed. Each has a live region around it.
import type { MouseEvent } from 'react';
import { useTranslation } from 'react-i18next';
import { useCheckout } from './useCheckout';

export function CheckoutNote({ className }: { className: string }) {
  const { t } = useTranslation();
  const { state, isRunning, start } = useCheckout();
  if (!state) return null;

  function handleRetry(event: MouseEvent) {
    // The button disappears: the focus goes to the heading of the chat or the page.
    const place = event.currentTarget.closest('aside, main');
    place?.querySelector<HTMLElement>('[tabindex="-1"]')?.focus({ preventScroll: true });
    start();
  }

  return (
    <p className={isRunning ? undefined : className}>
      {t(`store.checkout.${state}`)}
      {(state === 'failed' || state === 'busy') && (
        <>
          {' '}
          <button type="button" className="link-btn" onClick={handleRetry}>
            {t('store.checkout.retry')}
          </button>
        </>
      )}
    </p>
  );
}
