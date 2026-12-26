// Whether the chat beside the page is open. Any page under `StoreLayout` can
// open it, for example the cart's checkout button. Without a name, `open` asks
// for one first, and the chat stays closed if the visitor does not give it.
import { type ReactNode, createContext, useContext, useMemo, useState } from 'react';
import { useSession } from '../session/SessionContext';
import { useVisitor } from '../visitor/VisitorContext';

interface ChatDockValue {
  isOpen: boolean;
  open: () => void;
  close: () => void;
}

const ChatDockContext = createContext<ChatDockValue | null>(null);

export function ChatDockProvider({ children }: { children: ReactNode }) {
  const { participant } = useSession();
  const { asVisitor } = useVisitor();
  // Open for one visitor, so it closes when their session ends.
  const [openFor, setOpenFor] = useState<string | null>(null);
  const isOpen = participant !== null && openFor === participant.participantId;
  const value = useMemo<ChatDockValue>(
    () => ({
      isOpen,
      open: () => asVisitor(({ participantId }) => setOpenFor(participantId)),
      close: () => setOpenFor(null),
    }),
    [isOpen, asVisitor],
  );
  return <ChatDockContext.Provider value={value}>{children}</ChatDockContext.Provider>;
}

export function useChatDock(): ChatDockValue {
  const value = useContext(ChatDockContext);
  if (!value) throw new Error('useChatDock must be used within a ChatDockProvider');
  return value;
}
