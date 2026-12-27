// The frame of the chat: a side panel that leaves the page usable on a PC, the
// whole screen on a phone. `StoreLayout` renders it once, so it survives moving
// between pages. Closed, its content stays mounted (a half-written message is
// kept) but `hidden`, so neither the keyboard nor a screen reader reaches it.
import { type KeyboardEvent, type ReactNode, type RefObject, useEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';
import { useChatDock } from './ChatDockContext';
import { CloseIcon } from './icons';
import { useVisibleScreen } from './useVisibleScreen';

export const CHAT_DOCK_ID = 'chat-dock';

export interface ChatDockProps {
  /** Gets the focus back when the dock closes. */
  toggleRef: RefObject<HTMLButtonElement | null>;
  /** It fills the screen, as on a phone. */
  isFullScreen: boolean;
  children: ReactNode;
}

export function ChatDock({ toggleRef, isFullScreen, children }: ChatDockProps) {
  const { t } = useTranslation();
  const { isOpen, close } = useChatDock();
  const dockRef = useRef<HTMLElement>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);
  const wasOpen = useRef(isOpen);
  useVisibleScreen(dockRef, isOpen && isFullScreen);

  useEffect(() => {
    if (wasOpen.current === isOpen) return;
    wasOpen.current = isOpen;
    if (isOpen) {
      titleRef.current?.focus({ preventScroll: true });
    } else if (dockRef.current?.contains(document.activeElement)) {
      // Closing from inside would drop the focus; closing from elsewhere keeps it.
      toggleRef.current?.focus({ preventScroll: true });
    }
  }, [isOpen, toggleRef]);

  function handleKeyDown(event: KeyboardEvent) {
    // `isComposing`: Escape can also end the input of an accented character.
    if (event.key !== 'Escape' || event.nativeEvent.isComposing) return;
    event.stopPropagation();
    close();
  }

  return (
    <aside
      ref={dockRef}
      id={CHAT_DOCK_ID}
      className="dock"
      aria-labelledby="chat-dock-title"
      hidden={!isOpen}
      onKeyDown={handleKeyDown}
    >
      <div className="dock__head">
        <h2 ref={titleRef} id="chat-dock-title" className="h3" tabIndex={-1}>
          {t('store.chat.label')}
        </h2>
        <button
          type="button"
          className="icon-btn icon-btn--square"
          aria-label={t('store.chat.close')}
          title={t('store.chat.close')}
          onClick={close}
        >
          <CloseIcon className="icon" />
        </button>
      </div>
      {children}
    </aside>
  );
}
