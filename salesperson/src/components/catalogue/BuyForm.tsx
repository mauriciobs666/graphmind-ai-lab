// Quantity and "Add to cart" of the product page. Sending the click, and all
// rules about its answer, are behind `useAddToCart`.
import { type FormEvent, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import type { CatalogueProduct } from '../../api/catalogue';
import { MAX_PER_CLICK, useAddToCart } from '../../cart/useAddToCart';
import { useQuantityInCart } from '../../cart/useQuantityInCart';
import { useAboveKeyboard } from '../../layout/useAboveKeyboard';
import { APP_PATHS } from '../../routePaths';

/** The nearest quantity the shop takes; 1 for anything that is no number. */
function toQuantity(text: string): number {
  return Math.min(MAX_PER_CLICK, Math.max(1, Math.floor(Number(text)) || 1));
}

export function BuyForm({ product }: { product: CatalogueProduct }) {
  const { t } = useTranslation();
  const { state, add, retry } = useAddToCart(product.productId);
  const inCart = useQuantityInCart(product.productId);
  // As typed. Corrected on sending, not on leaving the field: a click on the
  // button leaves it too, and would send a number the visitor has not seen.
  const [text, setText] = useState('1');
  const [isCorrected, setIsCorrected] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const submitRef = useRef<HTMLButtonElement>(null);
  const correctionRef = useRef<HTMLParagraphElement>(null);
  // The focus goes back to the field, so a phone's keyboard stays open.
  useAboveKeyboard(correctionRef, isCorrected);

  const isOff = state === 'sending' || state === 'unconfirmed';

  function step(by: number) {
    setIsCorrected(false);
    setText(String(toQuantity(String(toQuantity(text) + by))));
  }

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (isOff) return;
    const quantity = toQuantity(text);
    const isAccepted = text !== '' && Number(text) === quantity;
    setText(String(quantity));
    setIsCorrected(!isAccepted);
    if (isAccepted) add(quantity);
    else inputRef.current?.focus();
  }

  function handleRetry() {
    submitRef.current?.focus(); // "Try again" disappears
    retry();
  }

  return (
    <>
      <form className="buy" onSubmit={handleSubmit} noValidate>
        <div className="qty">
          <label htmlFor="quantity">{t('store.product.quantity')}</label>
          <div className="stepper">
            <button
              type="button"
              className="stepper__btn"
              aria-label={t('store.product.decrease')}
              aria-disabled={isOff}
              onClick={() => !isOff && step(-1)}
            >
              −
            </button>
            <input
              ref={inputRef}
              id="quantity"
              type="number"
              inputMode="numeric"
              min={1}
              max={MAX_PER_CLICK}
              value={text}
              readOnly={isOff}
              onChange={(event) => {
                setIsCorrected(false);
                setText(event.target.value);
              }}
            />
            <button
              type="button"
              className="stepper__btn"
              aria-label={t('store.product.increase')}
              aria-disabled={isOff}
              onClick={() => !isOff && step(1)}
            >
              +
            </button>
          </div>
        </div>
        {/* `aria-disabled`, not `disabled`: that would throw the focus away. */}
        <button
          ref={submitRef}
          type="submit"
          className="btn btn--primary btn--block"
          aria-disabled={isOff}
        >
          {t(state === 'sending' ? 'store.product.adding' : 'store.product.add')}
        </button>
      </form>
      <div className="note" role="status">
        {isCorrected && (
          <p ref={correctionRef}>
            {t('store.product.corrected', {
              quantity: text,
              max: MAX_PER_CLICK,
              button: t('store.product.add'),
            })}
          </p>
        )}
        {state === 'not-added' && <p>{t('store.product.notAdded')}</p>}
        {state === 'check-quantity' && (
          <p>{t('store.product.checkQuantity', { name: product.name })}</p>
        )}
        {state === 'unconfirmed' && (
          <p>
            {t('store.product.unconfirmed')}{' '}
            <button type="button" className="link-btn" onClick={handleRetry}>
              {t('store.product.retry')}
            </button>
          </p>
        )}
        {inCart > 0 && (
          <p>
            {t('store.product.inCart', { count: inCart })}{' '}
            <Link to={APP_PATHS.cart}>{t('store.product.viewCart')}</Link>
          </p>
        )}
      </div>
    </>
  );
}
