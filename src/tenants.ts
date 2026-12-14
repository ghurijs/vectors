// What vectors knows about the tenant model, read from `TENANTS.MODEL` without importing @ghuri/tenants.
import { apps, tryGetContext } from '@ghuri/core'
import { ForeignKey, type ModelClass } from '@ghuri/orm'

/** The `TENANTS.MODEL` class; undefined when it is unset or not installed (`ghuri check` reports that). */
export function tenantModelClass(): ModelClass | undefined {
  const settings = tryGetContext()?.settings as { TENANTS?: { MODEL?: string | ModelClass } } | undefined
  const model = settings?.TENANTS?.MODEL
  if (!model) return undefined
  if (typeof model !== 'string') return model
  try {
    return apps.getModel(model) as ModelClass
  } catch {
    return undefined
  }
}

/** The primary key of the tenant a row belongs to: the value of its foreign key to the tenant model. */
export function tenantOfRow(row: unknown): string | undefined {
  const Tenant = tenantModelClass()
  if (!Tenant || !row) return undefined
  for (const field of (row.constructor as ModelClass)._meta.concreteFields) {
    if (!(field instanceof ForeignKey) || field.relatedModel !== Tenant) continue
    const value = (row as Record<string, unknown>)[field.attname]
    return value === null || value === undefined ? undefined : String(value)
  }
  return undefined
}
