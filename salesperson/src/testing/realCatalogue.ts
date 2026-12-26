// `catalogueFrom` over the real content file, for unit tests. `import.meta.glob`
// rather than `import`, so building the bundle does not need `falkor-chat/`.
import type { Catalogue } from '../api/catalogue';
import { type CatalogueFile, type Language, catalogueFrom } from './catalogueFile';

const [file] = Object.values(
  import.meta.glob<CatalogueFile>('../../../falkor-chat/scripts/data/catalog.json', {
    eager: true,
    import: 'default',
  }),
);

export function realCatalogue(language: string): Catalogue {
  if (!file) throw new Error('falkor-chat/scripts/data/catalog.json was not found');
  return catalogueFrom(file, language as Language);
}
