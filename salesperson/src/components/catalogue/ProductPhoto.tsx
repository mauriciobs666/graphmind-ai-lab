// A product photo in a 3:2 frame. The frame has its size before the photo is
// there, so nothing moves when it arrives.
import { useTranslation } from 'react-i18next';
import type { CatalogueProduct } from '../../api/catalogue';

interface ProductPhotoProps {
  product: Pick<CatalogueProduct, 'imageUrl' | 'imageAlt'>;
  /** Extra class of the frame. */
  className?: string;
  /** Load it at once and first: the page's main photo. */
  isMain?: boolean;
  /** The text beside it says the same, so screen readers skip it. */
  isDecorative?: boolean;
}

export function ProductPhoto({ product, className, isMain, isDecorative }: ProductPhotoProps) {
  const { t } = useTranslation();
  return (
    <div className={className ? `frame ${className}` : 'frame'}>
      {product.imageUrl ? (
        <img
          src={product.imageUrl}
          alt={isDecorative ? '' : product.imageAlt}
          width={1500}
          height={1000}
          decoding="async"
          {...(isMain ? { fetchPriority: 'high' as const } : { loading: 'lazy' as const })}
        />
      ) : (
        <p className="frame__none">{t('store.photo.missing')}</p>
      )}
    </div>
  );
}
