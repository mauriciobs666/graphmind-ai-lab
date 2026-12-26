import { type RefObject, useLayoutEffect } from 'react';

/** Free space below the element, in pixels. */
const GAP = 8;
/** A phone's address bar takes less of the screen, its keyboard more. */
const LEAST_KEYBOARD_HEIGHT = 120;

/** When `isShown` turns true, scrolls the page just far enough that the element is
 * above the phone's keyboard, and once more if the keyboard opens later. Does
 * nothing if it can be seen already. */
export function useAboveKeyboard(ref: RefObject<HTMLElement | null>, isShown: boolean): void {
  useLayoutEffect(() => {
    // Without the keyboard; `window.innerHeight` has it in most browsers.
    const screen = window.visualViewport;
    if (!isShown || !screen) return;
    const heightAtFirst = screen.height;
    const widthAtFirst = window.innerWidth;
    const field = document.activeElement;

    function scroll() {
      const { bottom } = ref.current!.getBoundingClientRect();
      const hidden = bottom + GAP - (screen!.offsetTop + screen!.height);
      if (hidden > 0) window.scrollBy(0, hidden);
    }
    function handleResize() {
      // A turned phone and a zoomed page are no keyboard, and one that opens for
      // another field, the chat's for example, does not ask for this element.
      if (window.innerWidth !== widthAtFirst || screen!.scale > 1) return;
      if (document.activeElement !== field) return;
      if (heightAtFirst - screen!.height < LEAST_KEYBOARD_HEIGHT) return;
      screen!.removeEventListener('resize', handleResize);
      scroll();
    }

    scroll();
    screen.addEventListener('resize', handleResize);
    return () => screen.removeEventListener('resize', handleResize);
  }, [ref, isShown]);
}
