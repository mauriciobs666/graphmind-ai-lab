import type { Ref } from 'react';
import { useTranslation } from 'react-i18next';
import { CHAT_DOCK_ID } from './ChatDock';
import { useChatDock } from './ChatDockContext';
import { ChatIcon } from './icons';

export interface ChatToggleProps {
  ref: Ref<HTMLButtonElement>;
  className: string;
  inert?: boolean;
}

/** Opens and closes the chat beside the page. */
export function ChatToggle({ ref, className, inert }: ChatToggleProps) {
  const { t } = useTranslation();
  const { isOpen, open, close } = useChatDock();
  return (
    <button
      ref={ref}
      type="button"
      className={className}
      inert={inert}
      aria-expanded={isOpen}
      aria-controls={CHAT_DOCK_ID}
      onClick={isOpen ? close : open}
    >
      <ChatIcon className="icon" />
      {t('store.chat.toggle')}
    </button>
  );
}
