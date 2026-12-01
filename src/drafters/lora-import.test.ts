import { expect, it } from 'vitest'
import { installedMediaBases } from './lora-import.js'

it('offers a diffusion base only when the quant and all required companions are present', () => {
  const definition = {
    id: 'frames',
    modality: 'video',
    transformer: { quants: [{ id: 'q4', filename: 'quants/base.gguf', bytes: 5 }] },
    vae: { repo: 'org/vae', filename: 'files/vae.bin', bytes: 3 },
    text_encoders: [{ field: 'llm_vision', repo: 'org/optional', filename: 'clip.gguf', bytes: 10 }],
  }
  const catalog = { models: { frames: { kind: 'diffusion', format: 'diffusion', variants: {}, definition } } }
  const files = [
    { relativePath: 'frames/base.gguf', bytes: 5 },
    { relativePath: 'shared/org--vae/vae.bin', bytes: 3 },
  ]
  expect(installedMediaBases(catalog, files)).toEqual([{ model: 'frames:q4', mode: 'video' }])
  expect(installedMediaBases(catalog, files.slice(0, 1))).toEqual([])
})
