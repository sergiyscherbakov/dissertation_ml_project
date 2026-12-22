/* eslint-disable @typescript-eslint/no-explicit-any */
import { HEX } from '../api'

export function typeLabel(t: string, nodeTypes?: any[]): string {
  if (t === 'record') return 'Запис'
  const nt = nodeTypes?.find(n => n.type === t)
  if (nt?.source) return nt.source
  return t.replace(/^(e|v)_/, '')
}

export function edgeLabel(key: string, nodeTypes?: any[]): string {
  const [src, rel, dst] = key.split('__')
  if (rel === 'similar') return 'схожий запис → запис'
  if (rel === 'rev_has') return `${typeLabel(src, nodeTypes)} → запис`
  if (rel === 'has') return `запис → ${typeLabel(dst, nodeTypes)}`
  return `${typeLabel(src, nodeTypes)} → ${rel} → ${typeLabel(dst, nodeTypes)}`
}

export function typeColor(t: string, nodeTypes?: any[]): string {
  if (t === 'record') return HEX[0]
  const i = nodeTypes ? nodeTypes.findIndex(n => n.type === t) : 1
  return HEX[(Math.max(i, 1)) % HEX.length]
}

export function edgeColor(key: string, nodeTypes?: any[]): string {
  const [src, , dst] = key.split('__')
  if (src === 'record' && dst === 'record') return HEX[0]
  return typeColor(src === 'record' ? dst : src, nodeTypes)
}
