// Asks for a display name, in the language of the page, when the visitor first
// adds to the cart or opens the chat. The only step: no account, no password.
import { type FormEvent, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ApiError } from '../api/client';
import { useJoin } from '../api/hooks';
import { useLocale } from '../i18n/useLocale';

/** The most the server takes. */
const MAX_NAME_LENGTH = 60;

export interface NameDialogProps {
  isOpen: boolean;
  onCancel: () => void;
}

/** Every way joining can fail ends in one of these; none passes in silence. */
function failureText(error: Error): 'name' | 'connection' | 'failed' {
  // Dropped, offline, or not answered in time: the shop may not have heard it.
  if (!(error instanceof ApiError) || error.isTimeout) return 'connection';
  if (error.status === 422 && error.body?.field === 'displayName') return 'name';
  return 'failed';
}

export function NameDialog({ isOpen, onCancel }: NameDialogProps) {
  // Outlives the dialog: closed while the answer is on its way, a reopened one
  // waits for it instead of joining twice.
  const join = useJoin();
  return isOpen ? <OpenDialog join={join} onCancel={onCancel} /> : null;
}

function OpenDialog({ join, onCancel }: { join: ReturnType<typeof useJoin>; onCancel: () => void }) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  // Opened again while the name is on its way: that name.
  const [name, setName] = useState((join.isPending && join.variables?.displayName) || '');
  const [isMissing, setIsMissing] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // `showModal` keeps the page behind out of reach, and `close` gives the focus
  // back. A layout effect: `close` must come before React removes the element.
  useLayoutEffect(() => {
    const dialog = dialogRef.current!;
    dialog.showModal();
    inputRef.current?.focus();
    return () => dialog.close();
  }, []);

  // The failure shown last time says nothing about this one.
  useEffect(() => {
    if (!join.isPending) join.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const failure = isMissing
    ? 'name'
    : join.error && !join.isPending
      ? failureText(join.error)
      : null;

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (join.isPending) return;
    const displayName = name.trim();
    setIsMissing(!displayName);
    if (displayName) join.mutate({ displayName, language: locale });
    else inputRef.current?.focus();
  }

  return (
    <dialog
      ref={dialogRef}
      className="name-dialog"
      aria-labelledby="name-dialog-title"
      aria-describedby="name-dialog-text"
      onClose={(event) => {
        // The browser closed it (Escape, or Back on a phone). `open` again means
        // it was only shown anew.
        if (!event.currentTarget.open) onCancel();
      }}
    >
      <form className="name-dialog__form" onSubmit={handleSubmit} noValidate>
        <h2 id="name-dialog-title" className="h3">
          {t('store.name.heading')}
        </h2>
        <p id="name-dialog-text" className="body">
          {t('store.name.body')}
        </p>
        <div className="field">
          <label htmlFor="visitor-name">{t('store.name.label')}</label>
          <input
            ref={inputRef}
            id="visitor-name"
            type="text"
            autoComplete="given-name"
            maxLength={MAX_NAME_LENGTH}
            value={name}
            readOnly={join.isPending}
            aria-invalid={failure === 'name'}
            aria-describedby={failure === 'name' ? 'name-dialog-failure' : undefined}
            onChange={(event) => {
              setIsMissing(false);
              setName(event.target.value);
            }}
          />
        </div>
        {failure && (
          <p id="name-dialog-failure" className="name-dialog__failure" role="alert">
            {t(`store.name.failure.${failure}`, { max: MAX_NAME_LENGTH })}
          </p>
        )}
        <div className="actions">
          <button type="submit" className="btn btn--primary" aria-disabled={join.isPending}>
            {t(join.isPending ? 'store.name.sending' : 'store.name.submit')}
          </button>
          <button type="button" className="btn btn--ghost" onClick={onCancel}>
            {t('store.name.cancel')}
          </button>
        </div>
      </form>
    </dialog>
  );
}
