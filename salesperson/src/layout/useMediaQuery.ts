import { useSyncExternalStore } from 'react';

/** At this width and below the shop uses the phone's menu and full-screen chat.
 * 720px at the usual font size; in `em`, so that a larger one in the browser's
 * settings gets the roomier layout. `styles/synthwire.css` has the same number. */
export const PHONE_QUERY = '(max-width: 45em)';

export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (onChange) => {
      const list = window.matchMedia?.(query);
      list?.addEventListener('change', onChange);
      return () => list?.removeEventListener('change', onChange);
    },
    () => window.matchMedia?.(query).matches ?? false,
  );
}
