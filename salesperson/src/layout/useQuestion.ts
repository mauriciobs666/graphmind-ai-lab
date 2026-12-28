import { type RefObject, useEffect, useLayoutEffect, useState } from 'react';
import { ANSWERS_AFTER_MS } from './answersAfter';

/** For a question that opens in the place of the button pressed, `box` around it. The
 * page moves just far enough to show all of it, at once: later, the answers would move
 * under the visitor's finger. A second press can therefore land on an answer, so those
 * count only once `canAnswer` is true, and never from a press that began before that. */
export function useQuestion(box: RefObject<HTMLElement | null>, isOpen: boolean): boolean {
  const [canAnswer, setCanAnswer] = useState(false);
  useLayoutEffect(() => {
    if (isOpen) box.current?.scrollIntoView?.({ block: 'nearest', behavior: 'instant' });
  }, [box, isOpen]);
  useEffect(() => {
    const question = box.current;
    if (!isOpen || !question) return;
    const timer = setTimeout(() => setCanAnswer(true), ANSWERS_AFTER_MS);
    // A press can end late, or wait for a busy page: its own time says when it began.
    const from = performance.now() + ANSWERS_AFTER_MS;
    let isEarly = false;
    // These go with the question.
    question.addEventListener('pointerdown', (event) => (isEarly = event.timeStamp < from), true);
    // It does not take the focus from the question either.
    question.addEventListener('mousedown', (event) => isEarly && event.preventDefault(), true);
    question.addEventListener(
      'click',
      (event) => {
        // `detail` is 0 for the keyboard.
        if (isEarly && event.detail > 0) event.stopPropagation();
        isEarly = false; // some screen readers click without a press
      },
      true,
    );
    return () => {
      clearTimeout(timer);
      setCanAnswer(false);
    };
  }, [box, isOpen]);
  return canAnswer;
}
