import { type RefObject, useLayoutEffect } from 'react';

/** Gives the element `--visible-top` and `--visible-height`: the part of the screen
 * that the phone's keyboard leaves free. Without it the keyboard covers the text field
 * of a full-screen part, or pushes its head off the screen. */
export function useVisibleScreen(ref: RefObject<HTMLElement | null>, isOn: boolean): void {
  useLayoutEffect(() => {
    const element = ref.current;
    const screen = window.visualViewport;
    if (!isOn || !element || !screen) return;

    function fit() {
      if (screen!.scale > 1) return; // zoomed in, not covered
      element!.style.setProperty('--visible-top', `${screen!.offsetTop}px`);
      element!.style.setProperty('--visible-height', `${screen!.height}px`);
    }

    fit();
    screen.addEventListener('resize', fit);
    screen.addEventListener('scroll', fit);
    return () => {
      screen.removeEventListener('resize', fit);
      screen.removeEventListener('scroll', fit);
      element.style.removeProperty('--visible-top');
      element.style.removeProperty('--visible-height');
    };
  }, [ref, isOn]);
}
