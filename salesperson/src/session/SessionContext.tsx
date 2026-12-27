// The one place the two credentials live as React state. `useSession()` is
// one of S12a's named exports (docs/plans/salesperson-ui.md §5.1's S12a row)
// — every other module in this tree reads/writes credentials through it
// rather than touching `./storage` directly, so there is exactly one path
// that can drift from localStorage.
import {
  type ReactNode,
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from 'react';
import {
  SESSION_STORAGE_KEYS,
  clearParticipantSession,
  clearPresenterSession,
  loadParticipantSession,
  loadPresenterSession,
  participantAuthHeader,
  saveParticipantSession,
  savePresenterSession,
} from './storage';
import type { ParticipantSession, PresenterSession } from './types';

interface SessionContextValue {
  participant: ParticipantSession | null;
  presenter: PresenterSession | null;
  setParticipant: (session: ParticipantSession) => void;
  /** C3 — clears only the participant credential. With `refused`, the
   * `Authorization` header the server refused, only if it is that session's:
   * one begun since stays, is used from now on, and the answer is `false`. */
  clearParticipant: (refused?: string) => boolean;
  setPresenter: (session: PresenterSession) => void;
  /** C2 — clears only the presenter credential. */
  clearPresenter: () => void;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export function SessionProvider({ children }: { children: ReactNode }) {
  const [participant, setParticipantState] = useState<ParticipantSession | null>(
    () => loadParticipantSession(),
  );
  const [presenter, setPresenterState] = useState<PresenterSession | null>(
    () => loadPresenterSession(),
  );

  const setParticipant = useCallback((session: ParticipantSession) => {
    saveParticipantSession(session);
    setParticipantState(session);
  }, []);

  // The same visitor in every tab of this browser: one who has given a name in
  // another tab is not asked again here, and does not get a second cart.
  useEffect(() => {
    function handleStorage({ key }: StorageEvent) {
      if (key === SESSION_STORAGE_KEYS.participant || key === null) {
        setParticipantState(loadParticipantSession());
      }
    }
    window.addEventListener('storage', handleStorage);
    return () => window.removeEventListener('storage', handleStorage);
  }, []);

  const clearParticipant = useCallback((refused?: string) => {
    // Not the state: this tab may have missed another tab's new session.
    const stored = loadParticipantSession();
    if (stored && refused !== undefined && participantAuthHeader(stored) !== refused) {
      setParticipantState(stored);
      return false;
    }
    clearParticipantSession();
    setParticipantState(null);
    return true;
  }, []);

  const setPresenter = useCallback((session: PresenterSession) => {
    savePresenterSession(session);
    setPresenterState(session);
  }, []);

  const clearPresenter = useCallback(() => {
    clearPresenterSession();
    setPresenterState(null);
  }, []);

  const value = useMemo<SessionContextValue>(
    () => ({
      participant,
      presenter,
      setParticipant,
      clearParticipant,
      setPresenter,
      clearPresenter,
    }),
    [
      participant,
      presenter,
      setParticipant,
      clearParticipant,
      setPresenter,
      clearPresenter,
    ],
  );

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession(): SessionContextValue {
  const ctx = useContext(SessionContext);
  if (!ctx) {
    throw new Error('useSession must be used within a SessionProvider');
  }
  return ctx;
}
