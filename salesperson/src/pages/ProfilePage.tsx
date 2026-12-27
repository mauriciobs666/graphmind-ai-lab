import { useTranslation } from 'react-i18next';
import type { StateResponse } from '../api/endpoints';
import { isSupportedLocale } from '../i18n/config';
import { LANGUAGE_NAMES } from '../i18n/languageNames';
import { EmptyPage } from './EmptyPage';
import { ResetSession } from './ResetSession';
import { VisitorPage } from './VisitorPage';

export function ProfilePage() {
  const { t } = useTranslation();
  return (
    <VisitorPage
      heading={t('store.page.profile')}
      crumb={t('store.profile.crumb')}
      empty={<EmptyPage title={t('store.profile.emptyTitle')} body={t('store.profile.emptyBody')} />}
    >
      {(state) => (
        <div className="profile">
          <Details state={state} />
          <ResetSession visit={state.visit} />
        </div>
      )}
    </VisitorPage>
  );
}

function Details({ state: { profile, language, languageLocked } }: { state: StateResponse }) {
  const { t } = useTranslation();
  return (
    <section className="summary" aria-labelledby="details-title">
      <h2 id="details-title" className="h3">
        {t('store.profile.details')}
      </h2>
      <dl className="facts">
        <div>
          <dt>{t('store.profile.name')}</dt>
          <dd>{profile.name}</dd>
        </div>
        <div>
          <dt>{t('store.profile.language')}</dt>
          <dd>
            {isSupportedLocale(language) ? LANGUAGE_NAMES[language] : language}
            {languageLocked && <p className="note">{t('store.language.locked')}</p>}
          </dd>
        </div>
        <div>
          <dt>{t('store.profile.address')}</dt>
          <dd>{profile.deliveryAddress ?? t('store.profile.noAddress')}</dd>
        </div>
      </dl>
    </section>
  );
}
