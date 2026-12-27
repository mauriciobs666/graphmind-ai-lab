import { useQueryClient } from '@tanstack/react-query';
import { useSyncExternalStore } from 'react';
import { useChatDock } from '../layout/ChatDockContext';
import { useSession } from '../session/SessionContext';
import { type CheckoutState, checkoutOf, isRunning } from './checkout';

export interface UseCheckout {
  state: CheckoutState | undefined;
  /** Until its message is in the chat, the visitor cannot send one of their own. */
  isRunning: boolean;
  /** Opens the chat, where the agent speaks first. Stays on the page when the visitor
   * has to look at the cart first. */
  start: () => void;
  forget: () => void;
}

export function useCheckout(): UseCheckout {
  const checkout = checkoutOf(useQueryClient());
  const { participant } = useSession();
  const { open } = useChatDock();
  const state = useSyncExternalStore(checkout.subscribe, checkout.state);
  return {
    state,
    isRunning: isRunning(state),
    start: () => {
      // In the click itself: on a phone, opening the chat is a step of the history.
      if (participant && checkout.start(participant)) open();
    },
    forget: () => checkout.forget(),
  };
}
