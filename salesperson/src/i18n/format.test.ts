import { describe, expect, it } from 'vitest';
import {
  formatCurrency,
  formatDate,
  formatPrice,
  formatRuleAmount,
  formatSpend,
  formatSpendStep,
} from './format';

describe('formatCurrency', () => {
  it('uses locale-appropriate decimal separators', () => {
    // en-US: period decimal. pt-BR/es use a comma instead (and, per this
    // runtime's CLDR data, group only from 10,000 up, so a 4-digit amount
    // is the sharper probe for the separator swap than grouping would be).
    expect(formatCurrency(1234.5, 'en')).toMatch(/1,?234\.50/);
    expect(formatCurrency(1234.5, 'pt-BR')).toMatch(/1\.?234,50/);
    expect(formatCurrency(1234.5, 'es')).toMatch(/1\.?234,50/);
  });

  it('honours an explicit currency', () => {
    expect(formatCurrency(10, 'en', 'EUR')).toContain('€');
  });
});

describe('formatDate', () => {
  it('renders the same instant differently across locales', () => {
    const instant = new Date(Date.UTC(2026, 0, 15, 10, 30));
    const en = formatDate(instant, 'en', { dateStyle: 'medium' });
    const ptBR = formatDate(instant, 'pt-BR', { dateStyle: 'medium' });
    const es = formatDate(instant, 'es', { dateStyle: 'medium' });

    expect(en).not.toBe(ptBR);
    expect(en).not.toBe(es);
  });

  it('accepts an epoch-ms number, matching this API surface\'s wire format', () => {
    const ms = Date.UTC(2026, 0, 15, 10, 30);
    expect(formatDate(ms, 'en')).toBe(formatDate(new Date(ms), 'en'));
  });
});

describe('formatSpend and formatSpendStep', () => {
  // `Intl` puts a no-break space between the sign and the number.
  const plain = (text: string) => text.replace(/\u00a0/g, ' ');

  it('names the dollar in every language', () => {
    expect(formatSpend(10.03, 'en')).toBe('US$10.03');
    expect(plain(formatSpend(10.03, 'pt-BR'))).toBe('US$ 10,03');
    expect(plain(formatSpend(10.03, 'es'))).toBe('10,03 US$');
  });

  it('rounds down to whole cents, so a total never reads as a step it has not reached', () => {
    expect(formatSpend(9.999, 'en')).toBe('US$9.99');
    expect(formatSpend(0.29, 'en')).toBe('US$0.29');
    expect(formatSpend(1.1, 'en')).toBe('US$1.10');
  });

  it('writes a step without empty cents', () => {
    expect(formatSpendStep(10, 'en')).toBe('US$10');
    expect(formatSpendStep(2.5, 'en')).toBe('US$2.50');
    expect(plain(formatSpendStep(10, 'pt-BR'))).toBe('US$ 10');
  });
});

it('formatPrice writes $1,234.56 and formatRuleAmount leaves out zero cents', () => {
  expect([1234.56, 10, 0, 29.9].map(formatPrice)).toEqual(['$1,234.56', '$10.00', '$0.00', '$29.90']);
  expect([150, 1500, 99.5].map(formatRuleAmount)).toEqual(['$150', '$1,500', '$99.50']);
});
