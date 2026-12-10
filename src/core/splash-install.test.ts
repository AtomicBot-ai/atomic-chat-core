import { createHash, randomUUID } from 'node:crypto'
import { link, mkdir, readFile, realpath, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'
import { expect, it, vi } from 'vitest'
import manifest from '../../test/fixtures/splash/manifest.json' with { type: 'json' }
import { makeTmpDataFolder } from '../../test/helpers/tmp-data-folder.js'
import { dataLayout } from '../config/index.js'
import type { SplashFileInput, SplashReplacementPlan, SplashVariantDescriptor } from '../contracts/index.js'
import { parseSplashManifest, type Build } from '../engine-builds/index.js'
import { ModelRegistry } from '../models/index.js'
import { wireSplash } from './splash.js'

const py = `
const { mkdirSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const plan = JSON.parse(process.argv.at(-1))
const prepared = join(plan.models, 'verified')
mkdirSync(prepared)
writeFileSync(join(prepared, 'model.json'), JSON.stringify({ family: 'Qwen4-35B-A3B' }))
console.log(JSON.stringify(prepared))
`

// The bundled interpreter fixture is a POSIX shell script supervised as a process group.
it.skipIf(process.platform === 'win32').each(['commit', 'rollback'] as const)(
  'recovers the first Splash owner generation with %s and publishes only a verified candidate',
  async (decision) => {
    const temp = await makeTmpDataFolder('atomic-first-splash-')
    try {
      const root = await realpath(temp.root)
      const layout = dataLayout(root)
      const release = parseSplashManifest(manifest, '0.25.0').releases[0]!
      const build: Build = {
        dir: join(root, 'build'),
        tag: release.release_id,
        backend_id: 'macos-arm64',
        installed_at_ms: 0,
        published_at: null,
        origin: 'downloaded',
        splashRelease: release,
      }
      const exe = join(build.dir, release.bundle.root, release.entrypoints.python)
      await mkdir(dirname(exe), { recursive: true })
      const script = join(root, 'fixture.cjs')
      await writeFile(script, py)
      await writeFile(exe, `#!/bin/sh\nexec "${process.execPath}" "${script}" "$@"\n`, { mode: 0o700 })
      const registry = new ModelRegistry(layout, 'llamacpp-upstream')
      const secondaryRegistry = new ModelRegistry(layout, 'splash')
      let stopAllowed = true
      const reopen = () =>
        wireSplash({
          layout,
          registry: (provider) =>
            provider === 'splash'
              ? secondaryRegistry
              : ['llamacpp-upstream', 'llamacpp'].includes(provider)
                ? registry
                : undefined,
          build: async () => build,
          catalog: async () => ({
            header: { schema_version: 1, splash_version: null },
            sources: {},
            profiles: [],
          }),
          settings: () => ({}),
          unifiedMemory: async () => 0,
          allowedHosts: [],
          claimGpu: async (_claim, _signal, granted) => {
            granted?.()
          },
          emit: () => {},
          sessions: () => [],
          stop: async () => stopAllowed,
        })
      const before = await reopen()
      const owner = { provider: 'llamacpp-upstream', model_id: 'first', variant_id: 'q4' } as const
      const reserved = await before.maintenance.begin({ request_id: 'reserve', owner, action: 'install' })
      const { operation_id: reservationId, generation_path: generation } = reserved
      const path = join(generation!, 'model.gguf')
      const marker = join(dirname(generation!), 'model.yml')
      await mkdir(generation!, { recursive: true })
      async function file(
        group: SplashFileInput['group'],
        role: SplashFileInput['role'],
        relative_path: string,
        local_path: string,
        content: string
      ): Promise<SplashFileInput> {
        await writeFile(local_path, content)
        return {
          group,
          role,
          relative_path,
          local_path,
          size: Buffer.byteLength(content),
          sha256: createHash('sha256').update(content).digest('hex'),
        }
      }
      const draftKey = 'a'.repeat(64)
      const draftDir = join(root, 'splash', 'auxiliary', draftKey)
      await mkdir(draftDir, { recursive: true })
      const descriptor: SplashVariantDescriptor = {
        owner,
        reservation_id: reservationId,
        model_id: 'atomic/splash-fixture',
        variant_id: 'q4',
        family: 'Qwen4-35B-A3B',
        quant: 'Q4_K_M',
        format: 'gguf',
        language_only: true,
        files: [
          await file('target', 'weight', 'model.gguf', path, 'GGUF'),
          await file('draft', 'config', 'config.json', join(draftDir, 'config.json'), '{}'),
          await file('draft', 'weight', 'model.safetensors', join(draftDir, 'model.safetensors'), 'draft'),
        ],
      }
      const check = await before.check({ descriptor })
      expect(check.fingerprint).toMatch(/^[a-f0-9]{64}$/)
      const preparation = await before.operations.begin({
        request_id: 'prepare',
        expected_fingerprint: check.fingerprint!,
        disposition: 'candidate',
        descriptor,
      })
      await vi.waitFor(
        () => expect(before.operations.get(preparation.operation_id).phase).toBe('prepared-candidate'),
        { timeout: 5000 }
      )
      expect(await registry.list()).toEqual([])
      expect(before.operations.bindings()).toEqual([])
      const model_yml = JSON.stringify({ model_path: path, name: 'Verified fixture', size_bytes: 4 })
      const stage = { candidate_operation_id: preparation.operation_id, model_yml }
      await expect(
        before.maintenance.stageInstall(reservationId, {
          ...stage,
          model_yml: JSON.stringify({ model_path: join(root, 'different.gguf') }),
        })
      ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
      const preview = await before.maintenance.stageInstall(reservationId, stage)
      const permit = '08b763cc-b9ac-4ca0-8d7a-0da3f421cf32'
      await before.maintenance.confirm(reservationId, {
        revision: preview.revision,
        dependencies: preview.dependencies,
        executor_pid: process.pid,
        permit,
      })
      if (decision === 'commit') {
        await before.maintenance.decide(reservationId, { permit, ready: true })
      }
      let after = await reopen()
      expect(after.maintenance.get(reservationId)).toMatchObject({ decision, phase: 'decided' })
      if (decision === 'commit') {
        await expect(
          after.maintenance.finish(reservationId, { permit, executor_pid: process.pid })
        ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
        await writeFile(marker, model_yml)
      } else {
        await expect(after.maintenance.decide(reservationId, { permit, ready: true })).rejects.toMatchObject({
          code: 'SPLASH_OPERATION_CONFLICT',
        })
      }
      const finish = { permit, executor_pid: process.pid }
      expect(await after.maintenance.finish(reservationId, finish)).toMatchObject({
        phase: 'finished',
        decision,
      })
      expect(await after.maintenance.finish(reservationId, finish)).toMatchObject({
        phase: 'finished',
        decision,
      })
      expect(await readFile(path, 'utf8')).toBe('GGUF')
      expect(after.operations.get(preparation.operation_id).phase).toBe(
        decision === 'commit' ? 'installed' : 'cancelled'
      )
      expect((await registry.list()).map(({ id }) => id)).toEqual(decision === 'commit' ? ['first'] : [])
      expect(after.operations.bindings()).toHaveLength(decision === 'commit' ? 1 : 0)
      if (decision === 'commit') {
        expect((await after.check({ model_id: descriptor.model_id })).compatibility).toBe('local-compatible')
        await expect(
          after.beginDraftCleanup({ id: randomUUID(), pid: process.pid, draft_key: draftKey })
        ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
        const alias = join(root, 'same-inode.gguf')
        await link(path, alias)
        for (const changed of [marker, dirname(generation!), alias]) {
          await expect(
            after.beginLegacyWrite({ id: randomUUID(), pid: process.pid, paths: [changed] })
          ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
        }
        const unrelated = await after.beginLegacyWrite({
          id: randomUUID(),
          pid: process.pid,
          paths: [join(root, 'unrelated')],
        })
        expect(await after.finishLegacyWrite({ id: unrelated.id, pid: process.pid })).toEqual(unrelated)
        const [originalBinding] = after.operations.bindings()
        const expected_version = createHash('sha256').update(model_yml).digest('hex')
        let currentMarker = model_yml
        for (const shouldCommit of [false, true]) {
          const replacement = await after.maintenance.begin({
            action: 'replace',
            request_id: 'reserve-replacement-' + shouldCommit,
            owner,
            expected_version,
          })
          const nextPath = join(replacement.generation_path!, 'model.gguf')
          await mkdir(dirname(nextPath), { recursive: true })
          const candidateDescriptor = {
            ...descriptor,
            reservation_id: replacement.operation_id,
            files: [
              await file('target', 'weight', 'model.gguf', nextPath, 'GGUFnew'),
              ...descriptor.files.slice(1),
            ],
          }
          const check = await after.check({ descriptor: candidateDescriptor })
          const next = await after.operations.begin({
            request_id: 'prepare-replacement-' + shouldCommit,
            expected_fingerprint: check.fingerprint!,
            disposition: 'candidate',
            descriptor: candidateDescriptor,
          })
          await vi.waitFor(
            () => expect(after.operations.get(next.operation_id).phase).toBe('prepared-candidate'),
            { timeout: 5000 }
          )
          const replacementMarker = JSON.stringify({ model_path: nextPath, name: 'New generation' })
          const stage = await after.maintenance.stageInstall(replacement.operation_id, {
            candidate_operation_id: next.operation_id,
            model_yml: replacementMarker,
          })
          expect(stage.dependencies).toEqual([originalBinding])
          expect((await after.check({ model_id: descriptor.model_id })).fingerprint).toBe(
            originalBinding!.fingerprint
          )
          expect(await readFile(marker, 'utf8')).toBe(model_yml)
          const { permit } = await after.maintenance.confirm(stage.operation_id, {
            revision: stage.revision,
            dependencies: stage.dependencies,
            executor_pid: process.pid,
          })
          if (shouldCommit) await after.maintenance.decide(stage.operation_id, { permit, ready: true })
          after = await reopen()
          const finish = { permit, executor_pid: process.pid }
          if (shouldCommit) {
            await expect(after.maintenance.finish(stage.operation_id, finish)).rejects.toMatchObject({
              code: 'SPLASH_OPERATION_CONFLICT',
            })
            await writeFile(marker, replacementMarker)
            currentMarker = replacementMarker
          }
          expect(await after.maintenance.finish(stage.operation_id, finish)).toMatchObject({
            decision: shouldCommit ? 'commit' : 'rollback',
            phase: 'finished',
          })
          expect(await readFile(path, 'utf8')).toBe('GGUF')
          expect(await readFile(marker, 'utf8')).toBe(currentMarker)
          expect(after.operations.bindings()).toMatchObject([
            {
              model_id: descriptor.model_id,
              variant_id: descriptor.variant_id,
              owner,
              fingerprint: shouldCommit ? check.fingerprint : originalBinding!.fingerprint,
            },
          ])
        }

        const [updated] = after.operations.localBindings()
        const secondDescriptor = {
          ...updated!.descriptor,
          model_id: 'atomic/shared-variant',
          variant_id: 'shared',
          owner: { provider: 'splash' as const, model_id: 'second', variant_id: 'other-profile' },
        }
        const secondaryDir = join(secondaryRegistry.modelsDir, 'second')
        const secondaryMarker = join(secondaryDir, 'model.yml')
        const secondaryPrevious = {
          model_path: updated!.descriptor.files[0]!.local_path,
          name: 'Second record',
        }
        const secondaryBytes = JSON.stringify(secondaryPrevious)
        await mkdir(secondaryDir, { recursive: true })
        await writeFile(secondaryMarker, secondaryBytes)
        const second = await after.operations.begin({
          request_id: 'another-binding',
          disposition: 'binding',
          descriptor: secondDescriptor,
          expected_fingerprint: (await after.check({ descriptor: secondDescriptor })).fingerprint!,
        })
        await vi.waitFor(() => expect(after.operations.get(second.operation_id).phase).toBe('installed'), {
          timeout: 5000,
        })
        const removal = await after.maintenance.begin({
          action: 'remove',
          request_id: 'preview-source-removal',
          owner: { ...owner, provider: 'llamacpp', variant_id: 'model-removal' },
          expected_version: createHash('sha256').update(currentMarker).digest('hex'),
        })
        expect(removal.dependencies.map(({ model_id }) => model_id).sort()).toEqual(
          [descriptor.model_id, secondDescriptor.model_id].sort()
        )
        await expect(
          after.maintenance.confirm(removal.operation_id, {
            revision: removal.revision,
            dependencies: removal.dependencies.slice(0, 1),
            executor_pid: process.pid,
            permit: randomUUID(),
          })
        ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
        expect(await readFile(marker, 'utf8')).toBe(currentMarker)
        expect(after.operations.bindings()).toHaveLength(2)

        const shared = await after.maintenance.begin({
          action: 'replace',
          request_id: 'shared-replacement',
          owner,
          expected_version: createHash('sha256').update(currentMarker).digest('hex'),
        })
        const sharedWeight = join(shared.generation_path!, 'model.gguf')
        await mkdir(dirname(sharedWeight), { recursive: true })
        const sharedDescriptor = {
          ...updated!.descriptor,
          reservation_id: shared.operation_id,
          files: [
            await file('target', 'weight', 'model.gguf', sharedWeight, 'GGUFshared'),
            ...descriptor.files.slice(1),
          ],
        }
        const sharedCandidate = await after.operations.begin({
          request_id: 'prepare-shared-replacement',
          disposition: 'candidate',
          descriptor: sharedDescriptor,
          expected_fingerprint: (await after.check({ descriptor: sharedDescriptor })).fingerprint!,
        })
        await vi.waitFor(
          () => expect(after.operations.get(sharedCandidate.operation_id).phase).toBe('prepared-candidate'),
          { timeout: 5000 }
        )
        await expect(
          after.maintenance.stageInstall(shared.operation_id, {
            candidate_operation_id: sharedCandidate.operation_id,
            model_yml: JSON.stringify({ model_path: sharedWeight }),
          })
        ).rejects.toMatchObject({ code: 'SPLASH_OPERATION_CONFLICT' })
        expect(after.operations.bindings()).toHaveLength(2)
        expect(await readFile(marker, 'utf8')).toBe(currentMarker)
        const replacementPlan = (await after.planReplacement(shared.operation_id, {
          candidate_operation_id: sharedCandidate.operation_id,
          include_registries: true,
        })) as SplashReplacementPlan
        const [dependent] = replacementPlan.descriptors
        const [registryUpdate] = replacementPlan.registries
        expect(registryUpdate).toEqual({
          owner: secondDescriptor.owner,
          expected_version: createHash('sha256').update(secondaryBytes).digest('hex'),
        })
        expect(dependent).toMatchObject({
          model_id: secondDescriptor.model_id,
          variant_id: secondDescriptor.variant_id,
          reservation_id: shared.operation_id,
          files: [{ local_path: sharedWeight }, ...secondDescriptor.files.slice(1)],
        })
        const dependentCandidate = await after.operations.begin({
          request_id: 'prepare-dependent',
          disposition: 'candidate',
          descriptor: dependent!,
          expected_fingerprint: (await after.check({ descriptor: dependent })).fingerprint!,
        })
        await vi.waitFor(
          () =>
            expect(after.operations.get(dependentCandidate.operation_id).phase).toBe('prepared-candidate'),
          { timeout: 5000 }
        )
        const groupMarker = JSON.stringify({ model_path: sharedWeight, name: 'Group update' })
        const secondaryNext = JSON.stringify({ ...secondaryPrevious, model_path: sharedWeight })
        const grouped = await after.maintenance.stageInstall(shared.operation_id, {
          candidate_operation_id: sharedCandidate.operation_id,
          additional_candidate_operation_ids: [dependentCandidate.operation_id],
          secondary_registry_updates: [{ ...registryUpdate, model_yml: secondaryNext }],
          model_yml: groupMarker,
        })
        const previousBindings = after.operations.bindings()
        expect(grouped.dependencies).toEqual(previousBindings)
        const groupConfirm = await after.maintenance.confirm(grouped.operation_id, {
          revision: grouped.revision,
          dependencies: grouped.dependencies,
          executor_pid: process.pid,
        })
        await after.maintenance.decide(grouped.operation_id, { permit: groupConfirm.permit, ready: true })
        after = await reopen()
        const finishGroup = { permit: groupConfirm.permit, executor_pid: process.pid }
        await expect(after.maintenance.finish(grouped.operation_id, finishGroup)).rejects.toMatchObject({
          code: 'SPLASH_OPERATION_CONFLICT',
        })
        expect(after.operations.bindings()).toEqual(previousBindings)
        expect(await readFile(marker, 'utf8')).toBe(currentMarker)
        await writeFile(marker, groupMarker)
        await expect(after.maintenance.finish(grouped.operation_id, finishGroup)).rejects.toMatchObject({
          code: 'SPLASH_OPERATION_CONFLICT',
        })
        await expect(
          after.beginLegacyWrite({ id: randomUUID(), pid: process.pid, paths: [secondaryMarker] })
        ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
        await expect(after.guardLoad('splash', secondDescriptor.owner.model_id)).rejects.toMatchObject({
          code: 'BACKEND_IN_USE',
        })
        expect(after.operations.bindings()).toEqual(previousBindings)
        expect(await readFile(secondaryMarker, 'utf8')).toBe(secondaryBytes)
        await writeFile(secondaryMarker, secondaryNext)
        await after.maintenance.finish(grouped.operation_id, finishGroup)
        await after.maintenance.finish(grouped.operation_id, finishGroup)
        currentMarker = groupMarker
        const bindings = after.operations.bindings()
        expect(bindings.map(({ model_id }) => model_id)).toEqual(
          previousBindings.map(({ model_id }) => model_id)
        )
        expect(bindings.map(({ fingerprint }) => fingerprint)).toEqual([
          after.operations.get(sharedCandidate.operation_id).result!.fingerprint,
          after.operations.get(dependentCandidate.operation_id).result!.fingerprint,
        ])
        for (const id of [sharedCandidate.operation_id, dependentCandidate.operation_id])
          expect(after.operations.get(id).phase).toBe('installed')
        expect((await registry.list()).map(({ id }) => id)).toEqual([owner.model_id])
        const secondBinding = bindings.find(({ model_id }) => model_id === secondDescriptor.model_id)!
        expect(await after.check({ model_id: secondBinding.model_id })).toMatchObject({
          compatibility: 'local-compatible',
          fingerprint: secondBinding.fingerprint,
        })
        expect((await secondaryRegistry.list()).map(({ id, yml }) => [id, yml.name])).toEqual([
          ['second', 'Second record'],
        ])
        const extraDetach = await after.maintenance.begin({
          action: 'detach',
          request_id: 'detach-extra',
          owner: secondBinding.owner,
          expected_version: secondBinding.fingerprint,
          binding: { model_id: secondBinding.model_id, variant_id: secondBinding.variant_id },
        })
        const extraConfirm = await after.maintenance.confirm(extraDetach.operation_id, {
          revision: extraDetach.revision,
          dependencies: extraDetach.dependencies,
        })
        await after.maintenance.decide(extraDetach.operation_id, { permit: extraConfirm.permit, ready: true })
        await after.maintenance.finish(extraDetach.operation_id, { permit: extraConfirm.permit })

        const [binding] = after.operations.bindings()
        const preview = await after.maintenance.begin({
          action: 'detach',
          request_id: 'detach-fixture',
          owner,
          expected_version: binding!.fingerprint,
          binding: { model_id: binding!.model_id, variant_id: binding!.variant_id },
        })
        stopAllowed = false
        const confirmed = () => {
          const state = after.maintenance.get(preview.operation_id)
          return after.maintenance.confirm(state.operation_id, {
            revision: state.revision,
            dependencies: state.dependencies,
          })
        }
        await expect(confirmed()).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
        expect(after.operations.bindings()).toEqual([binding])
        expect(await readFile(marker, 'utf8')).toBe(currentMarker)
        stopAllowed = true
        const { permit } = await confirmed()
        await after.maintenance.decide(preview.operation_id, { permit, ready: true })
        await after.maintenance.finish(preview.operation_id, { permit })
        expect(after.operations.bindings()).toEqual([])
        expect(await readFile(alias, 'utf8')).toBe('GGUF')
        const cleanup = await after.beginDraftCleanup({
          id: randomUUID(),
          pid: process.pid,
          draft_key: draftKey,
        })
        await expect(
          after.check({
            descriptor: {
              ...descriptor,
              owner: { ...owner, provider: 'external' },
              reservation_id: undefined,
            },
          })
        ).rejects.toMatchObject({ code: 'BACKEND_IN_USE' })
        await after.finishLegacyWrite({ id: cleanup.id, pid: process.pid })
        const released = await after.beginLegacyWrite({ id: randomUUID(), pid: process.pid, paths: [marker] })
        await after.finishLegacyWrite({ id: released.id, pid: process.pid })
      } else {
        const retry = await after.maintenance.begin({ request_id: 'reserve-again', owner, action: 'install' })
        expect(retry).toMatchObject({ phase: 'reserved' })
        expect(retry.generation_path).not.toBe(generation)
        expect(await readFile(path, 'utf8')).toBe('GGUF')
      }
    } finally {
      await temp.cleanup()
    }
  },
  12000
)
