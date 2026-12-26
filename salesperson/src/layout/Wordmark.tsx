import { WORDMARK } from '../shop';

export function Wordmark({ small = false }: { small?: boolean }) {
  return (
    <span className={small ? 'brand__word brand__word--sm' : 'brand__word'}>
      {WORDMARK[0]}
      <b>{WORDMARK[1]}</b>
    </span>
  );
}
