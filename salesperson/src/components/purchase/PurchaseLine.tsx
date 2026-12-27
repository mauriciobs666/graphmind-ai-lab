// One product in the cart or in an order. Name and price come from there, because an
// order keeps the ones it was placed with; photo and category from the catalogue, if the
// shop still sells the product.
import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { Link } from 'react-router-dom';
import type { CatalogueProduct } from '../../api/catalogue';
import { formatPrice } from '../../i18n/format';
import { productPath } from '../../routePaths';
import { ProductPhoto } from '../catalogue/ProductPhoto';

interface PurchaseLineProps {
  line: { productId: string; name: string; lineTotal: number };
  unitPrice: number;
  product: CatalogueProduct | undefined;
  /** Under the price. */
  action?: ReactNode;
  quantity: ReactNode;
}

export function PurchaseLine({ line, unitPrice, product, action, quantity }: PurchaseLineProps) {
  const { t } = useTranslation();
  const path = productPath(line.productId);
  return (
    <li className="line">
      {product ? (
        // The name beside it is the same link.
        <Link className="line__media" to={path} tabIndex={-1} aria-hidden="true">
          <ProductPhoto product={product} isDecorative />
        </Link>
      ) : (
        <div className="line__media">
          <div className="frame" />
        </div>
      )}
      <div className="line__info">
        {product && <p className="eyebrow">{product.categoryLabel}</p>}
        <h2 className="line__title">{product ? <Link to={path}>{line.name}</Link> : line.name}</h2>
        <p className="line__unit">{t('store.totals.each', { price: formatPrice(unitPrice) })}</p>
        {action}
      </div>
      {quantity}
      <p className="line__total price">{formatPrice(line.lineTotal)}</p>
    </li>
  );
}
