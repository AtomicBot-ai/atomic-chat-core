import { AtomicCoreError } from '../../../contracts/index.js'
import { readJsonBody, sendJson } from '../../http.js'
import type { Router } from '../../http.js'
import type { ControlRouteContext, ControlServerDeps } from '../types.js'

export function registerSplashRoutes(router: Router, deps: ControlServerDeps, { p }: ControlRouteContext) {
  const service = deps.splash
  if (!service) return
  const root = '/models/splash'
  router.post(p(root + '/legacy-write'), async (req, res) =>
    sendJson(res, 200, await service.beginLegacyWrite(await readJsonBody(req)))
  )
  router.post(p(root + '/draft-cleanup'), async (req, res) =>
    sendJson(res, 200, await service.beginDraftCleanup(await readJsonBody(req)))
  )
  router.post(p(root + '/legacy-write/finish'), async (req, res) =>
    sendJson(res, 200, await service.finishLegacyWrite(await readJsonBody(req)))
  )
  router.post(p(root + '/check'), async (req, res) =>
    sendJson(res, 200, await service.check(await readJsonBody(req)))
  )
  router.post(p(root + '/rebind-plan'), async (req, res) =>
    sendJson(res, 200, await service.planRebind(await readJsonBody(req)))
  )
  router.post(p(root + '/prepare'), async (req, res) =>
    sendJson(res, 202, await service.operations.begin(await readJsonBody(req)))
  )
  router.get(p(root + '/operations/:id'), (_req, res, { params }) =>
    sendJson(res, 200, service.operations.get(params.id!))
  )
  const maintenance = root + '/maintenance'
  router.post(p(maintenance), async (req, res) =>
    sendJson(res, 200, await service.maintenance.begin(await readJsonBody(req)))
  )
  router.get(p(maintenance + '/:id'), (_req, res, { params }) =>
    sendJson(res, 200, service.maintenance.get(params.id!))
  )
  router.post(p(maintenance + '/:id/plan-replacement'), async (req, res, { params }) =>
    sendJson(res, 200, await service.planReplacement(params.id!, await readJsonBody(req)))
  )
  router.post(p(maintenance + '/:id/stage'), async (req, res, { params }) =>
    sendJson(res, 200, await service.maintenance.stageInstall(params.id!, await readJsonBody(req)))
  )
  router.post(p(maintenance + '/:id/cancel'), async (req, res, { params }) =>
    sendJson(res, 200, await service.maintenance.cancelInstall(params.id!, await readJsonBody(req)))
  )
  for (const action of ['confirm', 'decide', 'finish'] as const) {
    router.post(p(maintenance + '/:id/' + action), async (req, res, { params }) =>
      sendJson(res, 200, await service.maintenance[action](params.id!, await readJsonBody(req)))
    )
  }
  router.post(p(root + '/operations/:id/cancel'), async (req, res, { params }) => {
    const body = await readJsonBody(req)
    if (!body || typeof body !== 'object' || Array.isArray(body) || Object.keys(body).length)
      throw new AtomicCoreError('INVALID_ARGUMENT', 'Send an empty JSON object.')
    sendJson(res, 200, await service.operations.cancel(params.id!))
  })
}
