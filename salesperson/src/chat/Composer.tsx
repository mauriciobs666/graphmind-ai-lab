// The text field and its button. The field is never `disabled`: that would throw away
// the focus, and the visitor may write on while the agent answers.
import { type FormEvent, type KeyboardEvent, useId } from 'react';
import { useTranslation } from 'react-i18next';

/** The most the server takes. */
export const MAX_MESSAGE_LENGTH = 2000;

export interface ComposerProps {
  text: string;
  onChange: (text: string) => void;
  /** Also while `canSend` is false: whoever gets it says why nothing is sent. */
  onSend: () => void;
  /** A message is on its way: its text stays as it is. */
  isSending: boolean;
  canSend: boolean;
}

export function Composer({ text, onChange, onSend, isSending, canSend }: ComposerProps) {
  const { t } = useTranslation();
  const id = useId();

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    onSend();
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== 'Enter' || event.shiftKey) return;
    // This Enter ends the choice of a character. Safari says so only by the code 229.
    if (event.nativeEvent.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    onSend();
  }

  return (
    <form className="composer" onSubmit={handleSubmit}>
      <label className="sr-only" htmlFor={id}>
        {t('store.chat.message')}
      </label>
      <textarea
        id={id}
        className="composer__field"
        rows={1}
        enterKeyHint="send"
        maxLength={MAX_MESSAGE_LENGTH}
        placeholder={t('store.chat.placeholder')}
        value={text}
        readOnly={isSending}
        onChange={(event) => onChange(event.target.value)}
        onKeyDown={handleKeyDown}
      />
      <button type="submit" className="btn btn--primary composer__send" aria-disabled={!canSend}>
        {t('store.chat.send')}
      </button>
    </form>
  );
}
