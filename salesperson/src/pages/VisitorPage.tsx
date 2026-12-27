// The frame of the pages about the visitor: cart, order, profile. They show what
// `/state` last said, also while the shop cannot be reached.
import type { ReactNode, RefObject } from 'react';
import { useTranslation } from 'react-i18next';
import type { StateResponse } from '../api/endpoints';
import { useShown } from '../api/useShownState';
import { Breadcrumb } from '../components/catalogue/Breadcrumb';
import { usePageTitle } from '../layout/usePageTitle';
import { useSession } from '../session/SessionContext';

interface VisitorPageProps {
  heading: string;
  /** Its name in the breadcrumb. */
  crumb: string;
  headingRef?: RefObject<HTMLHeadingElement | null>;
  /** What a visitor without a name sees: the shop knows nothing of them yet. */
  empty: ReactNode;
  children: (state: StateResponse) => ReactNode;
}

export function VisitorPage({ heading, crumb, headingRef, empty, children }: VisitorPageProps) {
  const { t } = useTranslation();
  const { participant } = useSession();
  const { state, isCutOff } = useShown();
  usePageTitle(heading);

  const problem = isCutOff && t(state ? 'store.visitor.cutOff' : 'store.visitor.unread');
  return (
    <div className="container page">
      <Breadcrumb current={crumb} />
      <h1 ref={headingRef} className="h1 h1--alone" tabIndex={-1}>
        {heading}
      </h1>
      {participant ? (
        <>
          <div className="page__status" role="status">
            {problem ? <p>{problem}</p> : !state && <p>{t('store.visitor.loading')}</p>}
          </div>
          {state && children(state)}
        </>
      ) : (
        empty
      )}
    </div>
  );
}
