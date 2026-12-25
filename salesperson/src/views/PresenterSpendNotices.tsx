// The spending notices on the presenter page (docs/plans/cyber-storefront.md
// §3.9, FR-19): one per US$ step passed and one for calls of unknown cost, each
// until dismissed, plus a message while the server is not counting. The server
// decides which notices are open; nothing about dismissal is kept here, so a
// reload or a dismissal elsewhere needs no extra handling.
import { type RefObject, useId, useLayoutEffect, useRef } from 'react';
import type { TFunction } from 'i18next';
import { useTranslation } from 'react-i18next';
import type { PresenterSpendResponse, SpendNotice } from '../api/endpoints';
import { useDismissSpendNotice, usePresenterSpend } from '../api/hooks';
import { formatSpend, formatSpendStep } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';

/** After the notices move, a click by mouse or touch counts for nothing this
 * long: it was aimed at what was there before, like the second click of a
 * double click. Too short to have read the notice that took the place. */
const SETTLE_MS = 1_000;

/** The unknown-cost notice gets a new `id` whenever another call joins it. It
 * keeps one key, so a poll does not replace the button that has the focus. */
function keyOf(notice: SpendNotice): string {
  return notice.calls === null ? notice.id : 'unknown';
}

function noticeText(
  notice: SpendNotice,
  spend: PresenterSpendResponse,
  t: TFunction,
  locale: string,
): string {
  // `spend.total` is the total now; `notice.total` was the total at that moment.
  const now = spend.total ?? 0;
  const total =
    now > 0 && now < 0.01
      ? t('presenter.spend.lessThan', { amount: formatSpend(0.01, locale) })
      : formatSpend(now, locale);
  if (notice.calls !== null) {
    return t('presenter.spend.unknown', { count: notice.calls, total });
  }
  const step = formatSpendStep(Number(notice.id), locale);
  return spend.unknownCalls
    ? t('presenter.spend.stepWithUnknown', { step, total, count: spend.unknownCalls })
    : t('presenter.spend.step', { step, total });
}

function problemText(spend: PresenterSpendResponse | undefined, t: TFunction): string | null {
  if (spend?.counting === false) return t('presenter.spend.notCounting');
  if (spend?.total === null) return t('presenter.spend.unreadable');
  return null;
}

interface NoticeItemProps {
  notice: SpendNotice;
  text: string;
  /** Hands the parent the element that takes the focus for this notice. */
  itemRef: (element: HTMLLIElement | null) => void;
  /** The notices moved a moment ago, so a pointer may point at the wrong one. */
  justMoved: () => boolean;
  onFocus: () => void;
  onBlur: () => void;
}

function NoticeItem({ notice, text, itemRef, justMoved, onFocus, onBlur }: NoticeItemProps) {
  const { t } = useTranslation();
  const textId = useId();
  const dismiss = useDismissSpendNotice();

  return (
    <li
      ref={itemRef}
      tabIndex={-1}
      onFocus={onFocus}
      onBlur={onBlur}
      className="flex flex-col gap-2 rounded-md border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900 sm:flex-row sm:items-start sm:justify-between sm:gap-4 dark:border-amber-800 dark:bg-amber-950/30 dark:text-amber-100"
    >
      <div>
        <p id={textId}>{text}</p>
        {dismiss.isError && (
          <p role="alert" className="mt-1 text-xs font-medium text-red-700 dark:text-red-300">
            {t('presenter.spend.dismissError')}
          </p>
        )}
      </div>
      {/* `aria-disabled`, not `disabled`: a disabled button loses the focus,
          which would strand a keyboard user when the dismissal fails. */}
      <button
        type="button"
        aria-describedby={textId}
        aria-disabled={dismiss.isPending}
        onClick={(event) => {
          // `detail` is 0 for a key press, which goes to the focused notice
          // wherever it moved.
          if (event.detail > 0 && justMoved()) return;
          if (!dismiss.isPending) dismiss.mutate(notice.id);
        }}
        className="shrink-0 self-start rounded-md border border-amber-400 px-3 py-1.5 text-xs font-medium transition hover:bg-amber-100 aria-disabled:cursor-not-allowed aria-disabled:opacity-60 dark:border-amber-700 dark:hover:bg-amber-900/40"
      >
        {dismiss.isPending ? t('presenter.spend.dismissing') : t('presenter.spend.dismiss')}
      </button>
    </li>
  );
}

interface PresenterSpendNoticesProps {
  /** Takes the focus when the notice that had it was the last one. */
  fallbackFocusRef: RefObject<HTMLElement | null>;
}

export function PresenterSpendNotices({ fallbackFocusRef }: PresenterSpendNoticesProps) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const { data: spend, unavailable, action } = usePresenterSpend();

  const notices = (spend?.notices ?? []).map((notice) => ({
    notice,
    key: keyOf(notice),
    text: spend ? noticeText(notice, spend, t, locale) : '',
  }));
  const problem = problemText(spend, t);

  const items = useRef(new Map<string, HTMLLIElement>());
  const shownKeys = useRef<string[]>([]);
  const shownLayout = useRef('');
  const movedAt = useRef(Number.NEGATIVE_INFINITY);
  const focusedKey = useRef<string | null>(null);
  const announcedIds = useRef(new Set<string>());
  const announcedProblem = useRef<string | null>(null);
  const statusRef = useRef<HTMLDivElement>(null);

  // Runs after every render and compares with the one before.
  useLayoutEffect(() => {
    const before = shownKeys.current;
    const keys = notices.map(({ key }) => key);
    shownKeys.current = keys;

    // Whatever comes, goes or changes places here moves the buttons.
    const layout = JSON.stringify([unavailable, problem, keys]);
    if (layout !== shownLayout.current) {
      shownLayout.current = layout;
      movedAt.current = performance.now();
    }

    // The visible notices are no live region: their totals change while the
    // page is open, and each change would be read out again. This says each
    // notice once, when it first appears.
    const news: string[] = [];
    // "Closed", not "dismissed": the unknown-cost notice also goes when a late
    // answer brings the cost. An unreadable record lists no notices, but closes none.
    if (spend?.total != null && before.some((key) => !keys.includes(key))) {
      news.push(t('presenter.spend.closed'));
    }
    if (problem !== announcedProblem.current) {
      announcedProblem.current = problem;
      if (problem) news.push(problem);
    }
    for (const { notice, text } of notices) {
      if (announcedIds.current.has(notice.id)) continue;
      announcedIds.current.add(notice.id);
      news.push(text);
    }
    // Written directly: a new text node is announced even if the words are the same.
    if (news.length > 0 && statusRef.current) statusRef.current.textContent = news.join(' ');

    // The focused notice is gone: go to the next one, else the one before,
    // else the page's heading. Never to a button, where a second Enter would
    // dismiss a notice nobody has read.
    const lost = focusedKey.current;
    if (lost === null || keys.includes(lost)) return;
    focusedKey.current = null;
    const index = before.indexOf(lost);
    const neighbour = [...before.slice(index + 1), ...before.slice(0, index).reverse()].find(
      (key) => keys.includes(key),
    );
    const target =
      neighbour === undefined ? fallbackFocusRef.current : items.current.get(neighbour);
    target?.focus();
  });

  // C2 — the credential is already cleared and the page is on its way out.
  if (action?.kind === 'clearPresenter') return null;

  return (
    <>
      <div ref={statusRef} role="status" className="sr-only" />
      {(unavailable || problem !== null || notices.length > 0) && (
        <section aria-label={t('presenter.spend.label')} className="flex flex-col gap-2">
          {unavailable && (
            <p className="text-xs text-amber-700 dark:text-amber-400">
              {t('presenter.spend.unavailable')}
            </p>
          )}
          {problem !== null && (
            <p className="rounded-md border border-red-200 bg-red-50 p-3 text-sm text-red-900 dark:border-red-900 dark:bg-red-950/30 dark:text-red-100">
              {problem}
            </p>
          )}
          {notices.length > 0 && (
            <ul className="flex flex-col gap-2">
              {notices.map(({ notice, key, text }) => (
                <NoticeItem
                  key={key}
                  notice={notice}
                  text={text}
                  itemRef={(element) => {
                    if (element) items.current.set(key, element);
                    else items.current.delete(key);
                  }}
                  justMoved={() => performance.now() - movedAt.current < SETTLE_MS}
                  onFocus={() => {
                    focusedKey.current = key;
                  }}
                  onBlur={() => {
                    focusedKey.current = null;
                  }}
                />
              ))}
            </ul>
          )}
        </section>
      )}
    </>
  );
}
