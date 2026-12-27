// The language of the shop, chosen in the header (docs/plans/cyber-storefront.md
// §3.4). Before a name it is this browser's; from then on it is the visitor's on
// the server, which the agent uses too. It is fixed once they have written to the
// agent, until a reset.
import { useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { ApiError } from '../api/client';
import { usePutLanguage } from '../api/hooks';
import { useShownState } from '../api/useShownState';
import { SUPPORTED_LOCALES } from '../i18n/config';
import { LANGUAGE_NAMES } from '../i18n/languageNames';
import { useLocale } from '../i18n/useLocale';
import { useSession } from '../session/SessionContext';
import { CloseIcon, GlobeIcon } from './icons';

export function LanguageMenu() {
  const { participant } = useSession();
  // Another visitor has another menu, without the last one's failed choice.
  return <Menu key={participant?.participantId} hasName={participant !== null} />;
}

function Menu({ hasName }: { hasName: boolean }) {
  const { t } = useTranslation();
  const { locale, setLocale } = useLocale();
  const languageLocked = useShownState()?.languageLocked;
  const isLocked = languageLocked ?? false;
  const change = usePutLanguage();
  // At once the one chosen, before the server has answered: an arrow key on the closed
  // menu goes on from the language it shows.
  const shown = change.isPending ? change.variables : locale;
  const selectRef = useRef<HTMLSelectElement>(null);

  const options = SUPPORTED_LOCALES.map((language) => (
    <option key={language} value={language} disabled={isLocked && language !== locale}>
      {LANGUAGE_NAMES[language]}
    </option>
  ));

  function choose(language: string) {
    if (hasName) change.mutate(language);
    else setLocale(language);
  }

  const isRefused =
    change.error instanceof ApiError && change.error.body?.error === 'language_locked';
  // The change has arrived after all, or a reset has opened the menu again. Then the
  // failure is forgotten, not hidden, or a later change would bring it back.
  const isOver =
    change.isError && (change.variables === locale || (isRefused && languageLocked === false));
  const hasFailed = change.isError && !isOver;
  const { reset } = change;
  useEffect(() => {
    if (isOver) reset();
  }, [isOver, reset]);

  // Both buttons of the message disappear when pressed.
  function handleRetry() {
    selectRef.current?.focus();
    if (change.variables !== undefined) change.mutate(change.variables);
  }

  function handleClose() {
    selectRef.current?.focus();
    reset();
  }

  return (
    <div className="lang">
      <span className="lang__box">
        <GlobeIcon className="icon" />
        <span aria-hidden="true">{shown.slice(0, 2).toUpperCase()}</span>
        {/* Invisible over the box: the browser's own menu, with full names. */}
        <select
          ref={selectRef}
          className="lang__select"
          aria-label={t('store.language.label')}
          title={t(isLocked ? 'store.language.locked' : 'store.language.label')}
          aria-busy={change.isPending}
          value={shown}
          onChange={(event) => choose(event.target.value)}
        >
          {/* A heading in the list, so that touch and keyboard find the reason too. */}
          {isLocked ? <optgroup label={t('store.language.locked')}>{options}</optgroup> : options}
        </select>
      </span>
      {hasFailed && (
        <div className="lang__note" role="alert">
          <p>{t(isRefused ? 'store.language.locked' : 'store.language.failed')}</p>
          {!isRefused && (
            <button type="button" className="link-btn" onClick={handleRetry}>
              {t('store.language.retry')}
            </button>
          )}
          <button
            type="button"
            className="lang__close"
            aria-label={t('store.language.close')}
            onClick={handleClose}
          >
            <CloseIcon className="icon" />
          </button>
        </div>
      )}
    </div>
  );
}
