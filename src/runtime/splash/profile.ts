import type {
  SplashCatalogCollection,
  SplashCatalogFile,
  SplashCatalogProfile,
  SplashFileGroup,
  SplashVariantDescriptor,
  SplashVariantChoice,
} from '../../contracts/index.js'

function pins(
  shelf: SplashCatalogCollection,
  group: SplashFileGroup,
  sourceId: string,
  files: SplashCatalogFile[]
) {
  const source = shelf.sources[sourceId]
  return files.map((file) => {
    const value = source?.files[file.path]
    return [group, file.role, file.install_path ?? file.path, value?.size, value?.sha256]
  })
}

/** Only an exact plan pinned by conf can be qualified before the local engine checks it. */
export function matchesSplashProfile(
  descriptor: SplashVariantDescriptor,
  shelf: SplashCatalogCollection
): boolean {
  const profile: SplashCatalogProfile | undefined = shelf.profiles.find(
    ({ id }) => id === descriptor.profile_id
  )
  if (
    !profile ||
    profile.family !== descriptor.family ||
    profile.format !== descriptor.format ||
    profile.quant !== descriptor.quant ||
    (!descriptor.language_only && !profile.vision)
  )
    return false
  const files = [
    ...pins(shelf, 'target', profile.target.source, profile.target.files),
    ...pins(shelf, 'draft', profile.draft.source, profile.draft.files),
    ...(descriptor.language_only ? [] : pins(shelf, 'vision', profile.target.source, profile.vision!.files)),
  ]
  const options = descriptor.files.some(({ group }) => group === 'adapter')
    ? (profile.adapters ?? [])
    : [undefined]
  const actual = descriptor.files.map((file) => [
    file.group,
    file.role,
    file.relative_path,
    file.size,
    file.sha256,
  ])
  return options.some((adapter) => {
    const expected = [...files, ...(adapter ? pins(shelf, 'adapter', adapter.source, adapter.files) : [])]
    return (
      actual.length === expected.length &&
      JSON.stringify(actual.map((file) => JSON.stringify(file)).sort()) ===
        JSON.stringify(expected.map((file) => JSON.stringify(file)).sort())
    )
  })
}

/** Return sibling plans under the same catalogue card, including a reason when vision is unavailable. */
export function splashProfileChoices(
  profileId: string,
  shelf: SplashCatalogCollection
): SplashVariantChoice[] {
  const selected = shelf.profiles.find(({ id }) => id === profileId)
  if (!selected) return []
  const key = (card: SplashCatalogProfile['card']) => ('model' in card ? card.model : card.id)
  return shelf.profiles
    .filter(({ card }) => key(card) === key(selected.card))
    .map((profile) => ({
      profile_id: profile.id,
      format: profile.format,
      quant: profile.quant,
      roles: [
        ...new Set(
          [
            profile.target.files,
            profile.draft.files,
            profile.vision?.files ?? [],
            ...(profile.adapters?.map(({ files }) => files) ?? []),
          ]
            .flat()
            .map(({ role }) => role)
        ),
      ],
      vision: !!profile.vision,
      ...(!profile.vision && {
        vision_unavailable_reason:
          profile.family === 'Flint'
            ? 'Flint supports text only.'
            : 'The catalogue has no pinned vision files for this variant.',
      }),
      adapter_sources: profile.adapters?.map(({ source }) => source) ?? [],
    }))
}
