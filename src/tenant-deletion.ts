// Deleting a tenant deletes its vectors. They carry the tenant in a namespace string, not in a foreign key, so no
// cascade reaches them, and they hold the documents' text.
import { apps } from '@ghuri/core'
import { onCommit, postDelete } from '@ghuri/orm'
import { VectorsError } from './errors'
import { isTenantScoped } from './scope'
import { tenantModelClass } from './tenants'
import { type Key, vectorIndexes } from './vector-index'

/**
 * Delete everything every tenant-scoped index holds for a tenant (`VectorIndex.clearTenant()`), which may be deleted
 * already. Every index is tried; a failure is thrown at the end.
 */
export async function clearTenantVectors(
  tenant: Key,
  opts: { background?: boolean | 'auto' } = {},
): Promise<void> {
  const failed: string[] = []
  let cause: unknown
  for (const index of vectorIndexes()) {
    if (!isTenantScoped(index.tenantScope)) continue
    try {
      await index.clearTenant(tenant, opts)
    } catch (err) {
      failed.push(index.name)
      cause ??= err
    }
  }
  if (!failed.length) return
  const reason = cause instanceof Error ? cause.message : String(cause)
  throw new VectorsError(
    `The vectors of tenant '${tenant}' were not deleted from ${failed.map((n) => `'${n}'`).join(', ')}: ${reason} Run \`ghuri clear_index ${failed.join(' ')} --tenant ${tenant}\`.`,
    { cause },
  )
}

/** Delete a tenant's vectors once its deletion is committed: as a task when `@ghuri/tasks` is loaded. */
export function connectTenantDeletion(): void {
  const Tenant = tenantModelClass()
  if (!Tenant) return
  postDelete.connect(
    async ({ instance, using }) => {
      const pk = (instance as { pk: unknown }).pk
      if (pk === null || pk === undefined) return
      const tenant = String(pk)
      await onCommit(() => clearTenantVectors(tenant, { background: 'auto' }), { using })
    },
    { sender: Tenant, uid: 'ghuri.vectors.tenantDeletion' },
  )
}

const HOOK_KEY = Symbol.for('ghuri.vectors.tenantHook')
if (!(globalThis as Record<symbol, unknown>)[HOOK_KEY]) {
  ;(globalThis as Record<symbol, unknown>)[HOOK_KEY] = true
  apps.onPopulate(() => connectTenantDeletion())
}
