// Whether the chat beside the page is open. Any page under `StoreLayout` can
// open it, for example the cart's checkout button.
import { type ReactNode, createContext, useContext, useMemo, useState } from 'react';

interface ChatDockValue {
  isOpen: boolean;
  open: () => void;
  close: () => void;
}

const ChatDockContext = createContext<ChatDockValue | null>(null);

export function ChatDockProvider({ children }: { children: ReactNode }) {
  const [isOpen, setIsOpen] = useState(false);
  const value = useMemo<ChatDockValue>(
    () => ({ isOpen, open: () => setIsOpen(true), close: () => setIsOpen(false) }),
    [isOpen],
  );
  return <ChatDockContext.Provider value={value}>{children}</ChatDockContext.Provider>;
}

export function useChatDock(): ChatDockValue {
  const value = useContext(ChatDockContext);
  if (!value) throw new Error('useChatDock must be used within a ChatDockProvider');
  return value;
}
