// The shop's rule for returns: so many days, as the server says, from delivery.
import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import i18n from '../../i18n/config';
import { ShopPolicies } from './ShopPolicies';

afterEach(async () => {
  cleanup();
  await i18n.changeLanguage('en');
});

describe('the rule for returns', () => {
  it.each([
    [
      'en',
      'Returns within 1 day of delivery',
      'Returns within 7 days of delivery',
      'Returns within 23 days of delivery',
    ],
    [
      'pt-BR',
      'Devolução em até 1 dia após a entrega',
      'Devolução em até 7 dias após a entrega',
      'Devolução em até 23 dias após a entrega',
    ],
    [
      'es',
      'Devoluciones hasta 1 día después de la entrega',
      'Devoluciones hasta 7 días después de la entrega',
      'Devoluciones hasta 23 días después de la entrega',
    ],
  ])('counts the days of the server from delivery in %s', async (language, one, seven, other) => {
    await i18n.changeLanguage(language);
    for (const [returnDays, rule] of [[1, one], [7, seven], [23, other]] as const) {
      render(
        <ShopPolicies
          policies={{ freeShippingFrom: 150, shippingCharge: 15, returnDays, warrantyYears: 2 }}
          className="perks"
        />,
      );
      expect(screen.getAllByRole('listitem')[1]).toHaveTextContent(new RegExp(`^${rule}$`));
      cleanup();
    }
  });
});
