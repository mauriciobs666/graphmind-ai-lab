// Who is visiting, for the parts of the shop that need to know
// (docs/plans/cyber-storefront.md §3.4). The pages work without a name; adding to
// the cart and opening the chat ask for one first.
import { type ReactNode, createContext, useContext, useEffect, useMemo, useState } from 'react';
import { useSession } from '../session/SessionContext';
import type { ParticipantSession } from '../session/types';
import { NameDialog } from './NameDialog';

/** What the visitor started. It gets the credential to use: the one it could see
 * when it was started is not there yet, or no longer valid. */
type VisitorAction = (session: ParticipantSession) => void;

interface VisitorValue {
  /** Runs `action` now, or after the visitor has given a name. Never, if they
   * close the dialog instead. */
  asVisitor: (action: VisitorAction) => void;
}

const VisitorContext = createContext<VisitorValue | null>(null);

export function VisitorProvider({ children }: { children: ReactNode }) {
  const { participant } = useSession();
  const [waiting, setWaiting] = useState<{ action: VisitorAction } | null>(null);

  // An effect, not the join's own callback: the name can also come from another
  // tab of the shop.
  useEffect(() => {
    if (!participant || !waiting) return;
    setWaiting(null);
    waiting.action(participant);
  }, [participant, waiting]);

  const value = useMemo<VisitorValue>(
    () => ({
      asVisitor: (action) => (participant ? action(participant) : setWaiting({ action })),
    }),
    [participant],
  );

  return (
    <VisitorContext.Provider value={value}>
      {/* Before the page, so that giving the focus back to it comes first, and
          whatever the action opens can take it from there. */}
      <NameDialog isOpen={waiting !== null && !participant} onCancel={() => setWaiting(null)} />
      {children}
    </VisitorContext.Provider>
  );
}

export function useVisitor(): VisitorValue {
  const value = useContext(VisitorContext);
  if (!value) throw new Error('useVisitor must be used within a VisitorProvider');
  return value;
}
