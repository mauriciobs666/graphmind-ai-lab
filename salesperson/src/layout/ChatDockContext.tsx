// Whether the chat beside the page is open. Any page under `StoreLayout` can open it,
// for example the cart's checkout button. Without a name, `open` asks for one first,
// and the chat stays closed if the visitor does not give it.
//
// On a phone the chat covers the page, and people leave such a view with Back. So there
// it is an entry of the browser's history: Back closes it and the page behind it is
// still the same. On a PC it stands beside the page, and Back changes the page.
import {
  type ReactNode,
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { useSession } from '../session/SessionContext';
import { useVisitor } from '../visitor/VisitorContext';
import { PHONE_QUERY, useMediaQuery } from './useMediaQuery';

interface ChatDockValue {
  isOpen: boolean;
  open: () => void;
  close: () => void;
}

const ChatDockContext = createContext<ChatDockValue | null>(null);

/** In both places the chat is open for one visitor, so it closes when their session
 * ends, and an old history entry does not open it for the next one. */
interface HistoryState {
  chatFor?: string;
}

export function ChatDockProvider({ children }: { children: ReactNode }) {
  const { participant } = useSession();
  const { asVisitor } = useVisitor();
  const navigate = useNavigate();
  const location = useLocation();
  const isPhone = useMediaQuery(PHONE_QUERY);
  const [openFor, setOpenFor] = useState<string | null>(null);

  const visitorId = participant?.participantId;
  const inHistory = (location.state as HistoryState | null)?.chatFor;
  const isEntry = visitorId !== undefined && inHistory === visitorId;
  const isOpen = isEntry || (visitorId !== undefined && openFor === visitorId);

  // A phone turned sideways can be as wide as a PC. There the chat stays open on the next
  // page too; turned back, Back closes it again.
  useEffect(() => {
    if (isEntry) setOpenFor(isPhone ? null : visitorId);
  }, [isEntry, isPhone, visitorId]);

  // For actions that run later, after the name dialog.
  const now = useRef({ location, isPhone, isEntry });
  /** The entry that is being left: a second tap must not go one step further. */
  const leaving = useRef<string>(null);
  useLayoutEffect(() => {
    if (now.current.location.key !== location.key) leaving.current = null;
    now.current = { location, isPhone, isEntry };
  }, [location, isPhone, isEntry]);

  const value = useMemo<ChatDockValue>(() => {
    function open(id: string) {
      const { pathname, search, hash, key } = now.current.location;
      if (!now.current.isPhone) {
        setOpenFor(id);
      } else if (leaving.current !== key) {
        leaving.current = key;
        const state: HistoryState = { chatFor: id };
        void navigate({ pathname, search, hash }, { state, preventScrollReset: true });
      }
    }
    return {
      isOpen,
      open: () => asVisitor(({ participantId }) => open(participantId)),
      close: () => {
        setOpenFor(null);
        const { key } = now.current.location;
        if (!now.current.isEntry || leaving.current === key) return;
        leaving.current = key;
        void navigate(-1);
      },
    };
  }, [isOpen, asVisitor, navigate]);
  // Opened on a phone held sideways, where it was no entry; upright, Back must close it.
  const needsEntry = isPhone && isOpen && !isEntry;
  useEffect(() => {
    if (!needsEntry) return;
    const { pathname, search, hash } = location;
    const state: HistoryState = { chatFor: visitorId };
    // Drawn at once: a Back between the entry and its drawing would leave the chat open.
    const options = { state, preventScrollReset: true, flushSync: true };
    void navigate({ pathname, search, hash }, options);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [needsEntry]);

  return <ChatDockContext.Provider value={value}>{children}</ChatDockContext.Provider>;
}

export function useChatDock(): ChatDockValue {
  const value = useContext(ChatDockContext);
  if (!value) throw new Error('useChatDock must be used within a ChatDockProvider');
  return value;
}
