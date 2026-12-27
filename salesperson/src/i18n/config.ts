// The one `i18next` instance for this SPA, wired to `react-i18next`. S12c's
// owned subtree (docs/plans/salesperson-ui.md §5.0/§5.1's S12c row).
//
// The three bundles below are the shipped locale set (§4.5, OQ-2): English
// (default), Brazilian Portuguese, Spanish — the same three
// `config.STOREFRONT_LOCALES` ships server-side
// (`falkor-chat/server/falkorchat/config.py`). The language menu offers these.
import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';
import en from '../locales/en.json';
import es from '../locales/es.json';
import ptBR from '../locales/pt-BR.json';
import { loadLanguage } from '../session/storage';

export const SUPPORTED_LOCALES = ['en', 'pt-BR', 'es'] as const;
export type SupportedLocale = (typeof SUPPORTED_LOCALES)[number];
export const DEFAULT_LOCALE: SupportedLocale = 'en';

export function isSupportedLocale(locale: string | null | undefined): locale is SupportedLocale {
  return SUPPORTED_LOCALES.some((supported) => supported === locale);
}

const storedLanguage = loadLanguage();

export const localeResources: Record<SupportedLocale, unknown> = {
  en,
  'pt-BR': ptBR,
  es,
};

// Guarded so importing this module twice (e.g. once from a test, once from
// the app) never double-registers the instance.
if (!i18n.isInitialized) {
  void i18n.use(initReactI18next).init({
    resources: {
      en: { translation: en },
      'pt-BR': { translation: ptBR },
      es: { translation: es },
    },
    // The visitor's last choice, never a guess from the browser's own settings.
    lng: isSupportedLocale(storedLanguage) ? storedLanguage : DEFAULT_LOCALE,
    fallbackLng: DEFAULT_LOCALE,
    interpolation: { escapeValue: false },
    returnNull: false,
  });
}

export default i18n;
