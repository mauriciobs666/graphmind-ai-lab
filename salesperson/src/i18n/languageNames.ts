import type { SupportedLocale } from './config';

/** Each language by its own name, so that it can be found whatever the language
 * of the page is. */
export const LANGUAGE_NAMES: Record<SupportedLocale, string> = {
  en: 'English',
  'pt-BR': 'Português (Brasil)',
  es: 'Español',
};
