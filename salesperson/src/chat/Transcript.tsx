// The messages, and where the visitor is in them. A new message moves the list only
// if the visitor was at its end; otherwise a button says that there is one.
//
// Every text is a text node, whatever is in it: nothing a message contains is ever
// read as HTML.
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import type { MessageRow } from '../api/endpoints';
import { formatDate } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';

/** This close to the end counts as being there. */
const NEAR_END_PX = 40;
/** What stays free above a long new message. */
const GAP_PX = 12;

export interface TranscriptProps {
  rows: readonly MessageRow[];
  /** Shown before the first message; not part of the conversation. */
  greeting: string | null;
  /** Closed, the list has no size and its place must be remembered. */
  isOpen: boolean;
}

export function Transcript({ rows, greeting, isOpen }: TranscriptProps) {
  const { t } = useTranslation();
  const scrollerRef = useRef<HTMLDivElement>(null);
  const listRef = useRef<HTMLUListElement>(null);
  const place = useRef({ top: 0, isAtEnd: true });
  /** How high the list was when it last came to rest. */
  const height = useRef(0);
  const laidOut = useRef<ReadonlySet<string>>(new Set());
  const [hasNewBelow, setHasNewBelow] = useState(false);
  // What is there on opening is not read out, only what comes after it.
  const [isLive, setIsLive] = useState(false);
  useEffect(() => setIsLive(isOpen), [isOpen]);

  function rememberPlace() {
    const { scrollTop, scrollHeight, clientHeight } = scrollerRef.current!;
    if (clientHeight === 0) return; // closed
    // The `scroll` event of an earlier move can come when the list is already lower, but
    // before the observer below has moved it: that visitor has not left the end.
    const isAtEnd = scrollHeight - scrollTop - Math.max(clientHeight, height.current) < NEAR_END_PX;
    place.current = { top: scrollTop, isAtEnd };
    if (isAtEnd) setHasNewBelow(false);
  }

  function goToEnd() {
    const scroller = scrollerRef.current!;
    scroller.scrollTop = scroller.scrollHeight;
    height.current = scroller.clientHeight; // just opened, the observer has not seen it yet
    rememberPlace();
  }

  useLayoutEffect(() => {
    if (!isOpen) return;
    const scroller = scrollerRef.current!;
    const known = laidOut.current;
    const firstNew = rows.findIndex(({ msgId }) => !known.has(msgId));
    const fresh = firstNew < 0 ? [] : rows.slice(firstNew);
    const isAnother = rows.every(({ msgId }) => !known.has(msgId));
    laidOut.current = new Set(rows.map(({ msgId }) => msgId));

    if (isAnother || fresh.some(({ role }) => role !== 'assistant')) {
      goToEnd();
    } else if (!place.current.isAtEnd) {
      scroller.scrollTop = place.current.top;
      if (fresh.length > 0) setHasNewBelow(true);
    } else {
      goToEnd();
      if (fresh.length === 0) return;
      // An answer longer than the list is read from its beginning.
      const item = listRef.current!.children[firstNew + (greeting === null ? 0 : 1)] as HTMLElement;
      const top = item.offsetTop - GAP_PX;
      if (top < scroller.scrollTop) scroller.scrollTop = top;
      rememberPlace();
    }
    // `greeting` changes only with the language, or together with `rows`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [rows, isOpen]);

  // The keyboard, the text field and the notes take room from the list: its end stays
  // in view for a visitor who was there.
  useEffect(() => {
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      height.current = scrollerRef.current!.clientHeight;
      if (place.current.isAtEnd) goToEnd();
    });
    observer.observe(scrollerRef.current!);
    return () => observer.disconnect();
  }, []);

  function handleNewClick() {
    scrollerRef.current!.focus({ preventScroll: true }); // the button disappears
    goToEnd();
  }

  return (
    <div className="chat__middle">
      <div
        ref={scrollerRef}
        className="chat__scroller"
        role="log"
        aria-live={isLive ? 'polite' : 'off'}
        aria-label={t('store.chat.log')}
        tabIndex={0}
        onScroll={rememberPlace}
      >
        <ul ref={listRef} role="list" className="chat__list">
          {greeting !== null && <Message text={greeting} isOwn={false} />}
          {rows.map(({ msgId, text, role, createdAt }) => (
            <Message key={msgId} text={text} isOwn={role !== 'assistant'} at={createdAt} />
          ))}
        </ul>
      </div>
      {hasNewBelow && (
        <button type="button" className="chat__new" onClick={handleNewClick}>
          {t('store.chat.new')} <span aria-hidden="true">↓</span>
        </button>
      )}
    </div>
  );
}

function Message({ text, isOwn, at }: { text: string; isOwn: boolean; at?: number }) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  return (
    <li className={isOwn ? 'msg msg--own' : 'msg'}>
      <span className="sr-only">{t(isOwn ? 'store.chat.you' : 'store.chat.agent')}</span>
      <p className="msg__text">{text}</p>
      {at !== undefined && (
        <time className="msg__time" dateTime={new Date(at).toISOString()}>
          {formatDate(at, locale, { timeStyle: 'short' })}
        </time>
      )}
    </li>
  );
}
