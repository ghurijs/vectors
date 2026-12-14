import { AppConfig, bufferIO, callCommand, getContextCarriers } from '@ghuri/core'
import { atomic, CharField, type Manager, Model, TextField } from '@ghuri/orm'
import { dummy } from '@ghuri/tasks'
import { useTaskBackend } from '@ghuri/tasks/testing'
import { runAsTenant, tenantModel, withoutTenant } from '@ghuri/tenants'
import { describe, expect, it, vi } from 'vitest'
import {
  clearTenantVectors,
  MemoryVectorStore,
  ModelIndex,
  TenantRequired,
  VECTOR_TASK_NAME,
  VectorDocument,
  VectorIndex,
  vectorStores,
} from '../src/index'
import { storeCases } from './backends'
import { useHarness } from './helpers'

export class Org extends Model({ name: new CharField({ maxLength: 50 }) }) {
  declare static objects: Manager<Org>
  static Meta = { appLabel: 'orgs' }
}
const OrgModel = tenantModel({ field: 'org', to: () => Org })
export class Note extends OrgModel({ text: new TextField() }) {
  declare static objects: Manager<Note>
  static Meta = { appLabel: 'orgs' }
}
class OrgsConfig extends AppConfig {
  name = 'orgs'
  override label = 'orgs'
  override models = { Org, Note }
}

const docs = new VectorIndex('test.docs', { chunk: false })
const shared = new VectorIndex('test.shared', { chunk: false, tenant: false })
const notes = new ModelIndex(Note, { text: ['text'], chunk: false })

const cases = storeCases({ TENANTS: { MODEL: 'orgs.Org' } }).filter((c) =>
  ['memory', 'database (sqlite)', 'database (pglite)', 'pgvector', 'vectorize'].includes(c.name),
)

for (const c of cases) {
  describe(`tenants: ${c.name}`, () => {
    const h = useHarness(
      () => ({ ...c.harness(), apps: [OrgsConfig] }),
      async () => {
        const store = vectorStores.get()
        if (store instanceof MemoryVectorStore) store.clear()
        ;(h.env as any).VECTORIZE?.vectors.clear()
      },
    )
    const orgs = async () => {
      const a = await Org.objects.create({ name: 'a' })
      const b = await Org.objects.create({ name: 'b' })
      return { a, b }
    }

    it('setup: @ghuri/tenants registers the tenant carrier, so indexes are scoped', async () => {
      await c.prepare?.()
      expect(getContextCarriers()).toContain('tenant')
    })

    it('keeps tenants apart and fails closed without a tenant', async () => {
      const { a, b } = await orgs()
      await runAsTenant(a, () => docs.index({ key: 'plan', text: 'Acme pricing plan is gold' }))
      await runAsTenant(b, () => docs.index({ key: 'plan', text: 'Beta pricing plan is silver' }))
      const hitsA = await runAsTenant(a, () => docs.search('pricing plan', { k: 10 }))
      const hitsB = await runAsTenant(b, () => docs.search('pricing plan', { k: 10 }))
      expect(hitsA.map((x) => x.text)).toEqual(['Acme pricing plan is gold'])
      expect(hitsB.map((x) => x.text)).toEqual(['Beta pricing plan is silver'])
      expect(hitsA[0].id).not.toBe(hitsB[0].id)

      await expect(docs.search('pricing')).rejects.toThrow(TenantRequired)
      await expect(docs.index({ key: 'x', text: 'x' })).rejects.toThrow(TenantRequired)
      await expect(docs.delete('plan')).rejects.toThrow(TenantRequired)
      await expect(docs.clear()).rejects.toThrow(TenantRequired)
      await expect(withoutTenant(() => docs.search('pricing'))).rejects.toThrow(TenantRequired)

      await runAsTenant(a, () => docs.clear())
      expect(await runAsTenant(a, () => docs.search('pricing plan'))).toEqual([])
      expect((await runAsTenant(b, () => docs.search('pricing plan'))).length).toBe(1)

      // tenant: false indexes are shared by every tenant.
      await shared.index({ key: 'tos', text: 'Terms of service' })
      expect((await runAsTenant(b, () => shared.search('terms')))[0].key).toBe('tos')
    })

    it('indexes tenant models on save, in the background with the tenant carried', async () => {
      const { a, b } = await orgs()
      const { backend, restore } = useTaskBackend(dummy())
      try {
        await runAsTenant(a, () => Note.objects.create({ text: 'Refunds take five days' }))
        await runAsTenant(b, () => Note.objects.create({ text: 'Refunds take ten days' }))
        expect(backend.results.map((r: any) => r.task.modulePath)).toEqual([
          VECTOR_TASK_NAME,
          VECTOR_TASK_NAME,
        ])
        expect(await runAsTenant(a, () => notes.search('refunds'))).toEqual([])
        await backend.runPending()
        const hitsA = await runAsTenant(a, () => notes.search('refunds', { k: 5 }))
        expect(hitsA.map((x) => x.object.text)).toEqual(['Refunds take five days'])
        const hitsB = await runAsTenant(b, () => notes.search('refunds', { k: 5 }))
        expect(hitsB.map((x) => x.object.text)).toEqual(['Refunds take ten days'])
      } finally {
        restore()
      }
    })

    it.each([
      ['platform code', false],
      ['platform code', true],
      ['the tenant itself', false],
      ['the tenant itself', true],
    ])('deleting a tenant deletes its vectors (by %s, as a task: %s)', async (by, asTask) => {
      const { a, b } = await orgs()
      const fill = async (org: Org) =>
        runAsTenant(org, async () => {
          await docs.index({ key: 'plan', text: `${org.name} pricing plan` })
          await docs.index({ key: 'draft', text: `${org.name} draft plan` }, { namespace: 'drafts' })
          await Note.objects.create({ text: `${org.name} note` })
        })
      const { backend, restore } = useTaskBackend(dummy())
      try {
        await fill(a)
        await fill(b)
        await backend.runPending()
        await shared.index({ key: 'tos', text: 'Terms of service' })
        const found = async (org: Org) =>
          runAsTenant(org, async () => [
            (await docs.search('plan', { k: 10 })).length,
            (await docs.search('plan', { k: 10, namespace: 'drafts' })).length,
            (await notes.search('note', { k: 10 })).length,
          ])
        expect(await found(a)).toEqual([1, 1, 1])
        if (!asTask) restore()
        const before = { pk: a.pk } as Org
        await (by === 'platform code' ? withoutTenant(() => a.delete()) : runAsTenant(a, () => a.delete()))
        if (asTask) {
          await backend.runPending()
          expect(backend.results.map((r: any) => r.status)).toEqual(backend.results.map(() => 'SUCCESSFUL'))
        }
        // The same primary key sees nothing, with or without the rows.
        expect(await found(before)).toEqual([0, 0, 0])
        expect(await VectorDocument.objects.filter({ namespace__contains: `t=${before.pk}` }).count()).toBe(0)
        expect(await found(b)).toEqual([1, 1, 1])
        expect((await shared.search('terms')).length).toBe(1)
      } finally {
        restore()
      }
    })

    it('a rolled back deletion keeps the vectors', async () => {
      const { a } = await orgs()
      await runAsTenant(a, () => docs.index({ key: 'plan', text: 'Acme pricing plan' }))
      await expect(
        atomic(async () => {
          await withoutTenant(() => a.delete())
          throw new Error('stop')
        }),
      ).rejects.toThrow('stop')
      expect((await runAsTenant({ pk: 1 } as Org, () => docs.search('plan'))).length).toBe(1)
    })

    it('clear_index --tenant clears one tenant, deleted or not, and no shared index', async () => {
      const { a, b } = await orgs()
      for (const org of [a, b]) {
        await runAsTenant(org, async () => {
          await docs.index({ key: 'plan', text: `${org.name} plan` })
          await docs.index({ key: 'draft', text: `${org.name} draft` }, { namespace: 'drafts' })
        })
      }
      await shared.index({ key: 'tos', text: 'Terms of service' })
      const count = (tenant: unknown, namespace?: string) =>
        runAsTenant({ pk: tenant }, async () => (await docs.search('plan draft', { k: 9, namespace })).length)
      const io = bufferIO()
      await callCommand(
        'clear_index',
        { index: ['test.docs'], tenant: String(a.pk), namespace: 'drafts' },
        io,
      )
      expect([await count(a.pk), await count(a.pk, 'drafts')]).toEqual([1, 0])
      await callCommand('clear_index', { tenant: String(a.pk) }, io)
      expect([await count(a.pk), await count(b.pk), await count(b.pk, 'drafts')]).toEqual([0, 1, 1])
      expect((await shared.search('terms')).length).toBe(1)
      expect(io.out.join('\n')).toContain("Skipping 'test.shared': shared by every tenant.")
      // A tenant with no row (deleted earlier): its leftovers can still be cleared.
      await runAsTenant({ pk: 9001 }, () => docs.index({ key: 'old', text: 'left behind' }))
      await callCommand('clear_index', { index: ['test.docs'], tenant: '9001' }, io)
      expect(await count(9001)).toBe(0)
      await expect(shared.clearTenant(a.pk)).rejects.toThrow(/not scoped to tenants/)
    })

    it('tells tenants apart by case and by prefix', async () => {
      for (const pk of ['Acme', 'acme', 'acme2']) {
        await runAsTenant({ pk }, async () => {
          await docs.index({ key: 'plan', text: 'plan' })
          await docs.index({ key: 'plan', text: 'plan' }, { namespace: 'drafts' })
        })
      }
      await docs.clearTenant('acme')
      const left = [...new Set((await VectorDocument.objects.all()).map((r) => r.namespace))].sort()
      expect(left).toEqual(['Acme', 'Acme|drafts', 'acme2', 'acme2|drafts'].map((n) => `test.docs|t=${n}`))
      for (const [pk, n] of [
        ['Acme', 1],
        ['acme', 0],
        ['acme2', 1],
      ] as const) {
        expect((await runAsTenant({ pk }, () => docs.search('plan', { namespace: 'drafts' }))).length).toBe(n)
      }
    })

    it('reports an index that could not be cleared, after trying the others', async () => {
      const { a } = await orgs()
      await runAsTenant(a, () => docs.index({ key: 'plan', text: 'plan' }))
      const spy = vi.spyOn(notes, 'clearTenant').mockRejectedValue(new Error('store is down'))
      try {
        await expect(clearTenantVectors(a.pk)).rejects.toThrow(
          /not deleted from 'orgs\.note': store is down.*clear_index orgs\.note --tenant/,
        )
        expect(await runAsTenant(a, () => docs.search('plan'))).toEqual([])
      } finally {
        spy.mockRestore()
      }
    })

    it('update_index --tenant indexes one tenant; without it the command fails closed', async () => {
      const { a, b } = await orgs()
      notes.disconnectSignals()
      try {
        await runAsTenant(a, () => Note.objects.create({ text: 'alpha note' }))
        await runAsTenant(b, () => Note.objects.create({ text: 'beta note' }))
        await expect(callCommand('update_index', { index: ['orgs.note'] }, bufferIO())).rejects.toThrow(
          TenantRequired,
        )
        const io = bufferIO()
        await callCommand('update_index', { index: ['orgs.note'], tenant: String(a.pk) }, io)
        expect(io.out.join('\n')).toMatch(/Indexed 1 Note rows/)
        expect((await runAsTenant(a, () => notes.search('note'))).map((x) => x.object.text)).toEqual([
          'alpha note',
        ])
        expect(await runAsTenant(b, () => notes.search('note'))).toEqual([])
      } finally {
        ;(notes as any).connectSignals()
      }
    })
  })
}
