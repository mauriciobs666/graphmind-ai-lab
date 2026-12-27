import { type ReactNode, useEffect } from 'react';
import { I18nextProvider } from 'react-i18next';
import i18n from './config';
import { useLocale } from './useLocale';

export function I18nProvider({ children }: { children: ReactNode }) {
  const { locale } = useLocale();

  // Screen readers choose their voice, and browsers hyphenate, by this.
  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  return <I18nextProvider i18n={i18n}>{children}</I18nextProvider>;
}
