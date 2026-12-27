import { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import { type Catalogue, type CatalogueProduct, useCatalogue } from '../api/catalogue';
import type { CartItem, OrderBlock, StateResponse } from '../api/endpoints';
import { useCartClicks } from '../cart/useCartClicks';
import { useClickedProducts } from '../cart/useClickedProducts';
import { CheckoutNote } from '../checkout/CheckoutNote';
import { useCheckout } from '../checkout/useCheckout';
import { PurchaseLine } from '../components/purchase/PurchaseLine';
import { Totals } from '../components/purchase/Totals';
import { formatPrice } from '../i18n/format';
import { useLocale } from '../i18n/useLocale';
import { useChatDock } from '../layout/ChatDockContext';
import { APP_PATHS, productsPath } from '../routePaths';
import { EmptyPage } from './EmptyPage';
import { VisitorPage } from './VisitorPage';

export function CartPage() {
  const { t } = useTranslation();
  const headingRef = useRef<HTMLHeadingElement>(null);
  const empty = (
    <EmptyPage title={t('store.cart.emptyTitle')} body={t('store.cart.emptyBody')} />
  );
  return (
    <VisitorPage
      heading={t('store.page.cart')}
      crumb={t('store.cart.crumb')}
      headingRef={headingRef}
      empty={empty}
    >
      {({ cart, order }) => (
        <>
          <CartNews
            items={cart.items}
            order={order}
            onLineGone={() => headingRef.current?.focus({ preventScroll: true })}
          />
          {cart.items.length > 0 ? <FilledCart cart={cart} /> : empty}
        </>
      )}
    </VisitorPage>
  );
}

interface CartNewsProps {
  items: CartItem[];
  /** The one placed last. */
  order: OrderBlock | null;
  onLineGone: () => void;
}

/** What there is to say about products that have no line: the ones just ordered or taken
 * out, and a click made on another page. */
function CartNews({ items, order, onLineGone }: CartNewsProps) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const catalogue = useCatalogue(locale).data;
  const clicked = useClickedProducts();
  /** The products taken out last, by name, or the order they went into. */
  const [news, setNews] = useState<{ gone: string[]; orderId?: string }>({ gone: [] });
  const shown = useRef({ items, orderId: order?.orderId });

  useEffect(() => {
    const left = new Map(items.map((item) => [item.productId, item.quantity]));
    const before = shown.current;
    const fewer = before.items.filter((item) => (left.get(item.productId) ?? 0) < item.quantity);
    shown.current = { items, orderId: before.orderId };
    // An order can be read one poll before the cart it was made of is empty.
    if (fewer.length === 0) return;
    shown.current.orderId = order?.orderId;
    const isOrdered = order !== null && order.orderId !== before.orderId;
    const ordered = new Set(isOrdered ? order.lines.map((line) => line.productId) : []);
    const missing = fewer.filter((item) => !left.has(item.productId));
    if (missing.length === 0 && !isOrdered) return;
    setNews({
      gone: missing.filter((item) => !ordered.has(item.productId)).map((item) => item.name),
      orderId: isOrdered ? order.orderId : undefined,
    });
    // The button that was pressed went with its line.
    if (missing.length > 0 && document.activeElement === document.body) onLineGone();
  }, [items, order, onLineGone]);

  const hasLine = (productId: string) => items.some((item) => item.productId === productId);
  return (
    <div className="page__status" role="status">
      {/* A reset takes the order away again. */}
      {news.orderId !== undefined && news.orderId === order?.orderId && (
        <p>
          {t('store.cart.ordered')} <Link to={APP_PATHS.order}>{t('store.cart.seeOrder')}</Link>
        </p>
      )}
      {news.gone.map((name) => (
        <p key={name}>{t('store.cart.removed', { name })}</p>
      ))}
      {clicked
        .filter((id) => !hasLine(id))
        .map((id) => (
          <ClickNote
            key={id}
            productId={id}
            name={catalogue?.products.find((product) => product.productId === id)?.name ?? id}
          />
        ))}
    </div>
  );
}

/** What came of the last click on a product, unless all is well. */
function ClickNote({ productId, name }: { productId: string; name: string }) {
  const { t } = useTranslation();
  const { state, retry } = useCartClicks(productId);
  if (state === 'refused') return <p>{t('store.cart.refused', { name })}</p>;
  if (state === 'check-quantity') return <p>{t('store.cart.checkQuantity', { name })}</p>;
  if (state !== 'unconfirmed') return null;
  return (
    <p>
      {t('store.cart.unconfirmed', { name })}{' '}
      <button
        type="button"
        className="link-btn"
        onClick={(event) => {
          // This button goes away while the shop tries again.
          const line = event.currentTarget.closest('.line');
          const next = line?.querySelector<HTMLElement>('.stepper__btn');
          (next ?? document.getElementById('main'))?.focus({ preventScroll: true });
          retry();
        }}
      >
        {t('store.cart.retry')}
      </button>
    </p>
  );
}

function FilledCart({ cart }: { cart: StateResponse['cart'] }) {
  const { t } = useTranslation();
  const { locale } = useLocale();
  const catalogue = useCatalogue(locale).data;
  return (
    <div className="cart">
      <ul className="lines" role="list" aria-label={t('store.cart.lines')}>
        {cart.items.map((item) => (
          <CartLine
            key={item.productId}
            item={item}
            product={catalogue?.products.find((product) => product.productId === item.productId)}
          />
        ))}
      </ul>
      <Summary cart={cart} policies={catalogue?.policies} />
    </div>
  );
}

function CartLine({ item, product }: { item: CartItem; product: CatalogueProduct | undefined }) {
  const { t } = useTranslation();
  const { state, add, remove } = useCartClicks(item.productId);
  const { name } = item;
  // The queue ignores a click on this product until the one before is settled.
  const isOff = state === 'sending' || state === 'unconfirmed';
  return (
    <PurchaseLine
      line={item}
      unitPrice={item.price}
      product={product}
      action={
        <>
          <button
            type="button"
            className="link-btn"
            aria-label={t('store.cart.removeName', { name })}
            aria-disabled={isOff}
            onClick={() => !isOff && remove()}
          >
            {t('store.cart.remove')}
          </button>
          <div className="line__note" role="status">
            <ClickNote productId={item.productId} name={name} />
          </div>
        </>
      }
      quantity={
        <div className="stepper stepper--sm">
          <button
            type="button"
            className="stepper__btn"
            aria-label={t('store.cart.decrease', { name })}
            aria-disabled={isOff}
            onClick={() => !isOff && remove(1)}
          >
            −
          </button>
          <output className="stepper__val" aria-label={t('store.cart.quantity', { name })}>
            {item.quantity}
          </output>
          <button
            type="button"
            className="stepper__btn"
            aria-label={t('store.cart.increase', { name })}
            aria-disabled={isOff}
            onClick={() => !isOff && add(1)}
          >
            +
          </button>
        </div>
      }
    />
  );
}

function Summary({
  cart,
  policies,
}: {
  cart: StateResponse['cart'];
  policies: Catalogue['policies'] | undefined;
}) {
  const { t } = useTranslation();
  const { isOpen } = useChatDock();
  const { isRunning, start } = useCheckout();
  const isFree = cart.shipping === 0;
  return (
    <aside className="summary" aria-labelledby="summary-title">
      <h2 id="summary-title" className="h3">
        {t('store.cart.summary')}
      </h2>
      <Totals totals={cart} />
      {isFree ? (
        <p className="note note--ok">{t('store.cart.isFree')}</p>
      ) : (
        policies && (
          <p className="note">
            {t('store.cart.toFree', {
              amount: formatPrice(policies.freeShippingFrom - cart.subtotal),
            })}
          </p>
        )
      )}
      <button
        type="button"
        className="btn btn--primary btn--block"
        aria-disabled={isRunning}
        onClick={start}
      >
        {t('store.cart.checkout')}
      </button>
      {/* The chat says it while it is open. */}
      <div className="note" role="status">
        {!isOpen && <CheckoutNote className="note--alert" />}
      </div>
      <Link className="more more--center" to={productsPath()}>
        {t('store.cart.continue')}
      </Link>
    </aside>
  );
}
