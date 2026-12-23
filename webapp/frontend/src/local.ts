/* eslint-disable @typescript-eslint/no-explicit-any */
// Власний датасет користувача в онлайн-версії: файли читаються і профілюються в браузері,
// на сервер нічого не передається. Логіка профілю повторює webapp/backend/profiling.py.
import type { ColumnProfile, Dataset, PartContent, PartSummary, Profile, Rows } from './api'

type Cell = string | number | boolean | null
interface LocalPart { summary: PartSummary; columns?: string[]; rows?: Cell[][]; tree?: any; text?: string; image?: string; hex?: PartContent['hex']; content?: PartContent }
const STORE: Record<string, LocalPart[]> = {}

export const isLocal = (id: string) => id.startsWith('local-')
export const LOCAL_FORMATS = ['CSV', 'TSV', 'TXT', 'XLSX', 'XLS', 'ODS', 'JSON', 'JSONL', 'зображення', 'будь-який текст']

// ───────── читання файлів ─────────

function delimiter(sample: string): string {
  const lines = sample.split(/\r?\n/).filter(l => l.trim()).slice(0, 20)
  let best = ',', score = -1
  for (const d of [',', ';', '\t', '|']) {
    const counts = lines.map(l => l.split(d).length - 1)
    if (!counts.length || counts[0] === 0) continue
    const same = counts.filter(c => c === counts[0]).length
    const s = same * 100 + counts[0]
    if (s > score) { score = s; best = d }
  }
  return best
}

function parseDelimited(text: string, d: string): string[][] {
  const out: string[][] = []
  let row: string[] = [], cur = '', q = false
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (q) {
      if (ch === '"') { if (text[i + 1] === '"') { cur += '"'; i++ } else q = false } else cur += ch
    } else if (ch === '"' && cur === '') q = true
    else if (ch === d) { row.push(cur); cur = '' }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++
      row.push(cur); cur = ''
      if (row.length > 1 || row[0] !== '') out.push(row)
      row = []
    } else cur += ch
  }
  if (cur !== '' || row.length) { row.push(cur); out.push(row) }
  return out
}

const NUM = /^[-+]?(\d+([.,]\d*)?|[.,]\d+)([eE][-+]?\d+)?$/
function cell(v: any): Cell {
  if (v === undefined || v === null) return null
  if (typeof v === 'number') return Number.isFinite(v) ? v : null
  if (typeof v === 'boolean') return v
  if (v instanceof Date) return isNaN(v.getTime()) ? null : v.toISOString().slice(0, 19).replace('T00:00:00', '')
  if (typeof v === 'object') return JSON.stringify(v).slice(0, 300)
  const s = String(v).trim()
  if (s === '' || /^(nan|null|none|na|n\/a)$/i.test(s)) return null
  return s
}

// приводить стовпці, де всі значення схожі на числа або true/false, до відповідного типу
function typeColumns(rows: Cell[][], ncol: number) {
  for (let c = 0; c < ncol; c++) {
    let allNum = true, allBool = true, any = false
    for (const r of rows) {
      const v = r[c]
      if (v === null) continue
      any = true
      if (typeof v === 'number') { allBool = false; continue }
      if (typeof v === 'boolean') { allNum = false; continue }
      if (!NUM.test(v.replace(/\s/g, ''))) allNum = false
      if (!/^(true|false)$/i.test(v)) allBool = false
      if (!allNum && !allBool) break
    }
    if (!any) continue
    if (allBool) for (const r of rows) { const v = r[c]; if (typeof v === 'string') r[c] = v.toLowerCase() === 'true' }
    else if (allNum) for (const r of rows) { const v = r[c]; if (typeof v === 'string') r[c] = Number(v.replace(/\s/g, '').replace(',', '.')) }
  }
}

function makeTable(name: string, source: string, fmt: string, header: any[], body: any[][], note: string): LocalPart {
  const ncol = Math.max(header.length, ...body.slice(0, 1000).map(r => r.length))
  const seen: Record<string, number> = {}
  const columns = Array.from({ length: ncol }, (_, i) => {
    let h = header[i] === undefined || header[i] === null || String(header[i]).trim() === '' ? `стовпець_${i + 1}` : String(header[i]).trim()
    if (seen[h] !== undefined) h = `${h}_${++seen[h]}`; else seen[h] = 0
    return h
  })
  const rows = body.map(r => Array.from({ length: ncol }, (_, i) => cell(r[i])))
  typeColumns(rows, ncol)
  return { summary: { index: 0, name, kind: 'table', source, format: fmt, note, rows: rows.length, cols: ncol }, columns, rows }
}

function recordsTable(name: string, source: string, fmt: string, recs: any[], note: string): LocalPart {
  const keys: string[] = []
  const seen = new Set<string>()
  for (const r of recs.slice(0, 2000)) for (const k of Object.keys(r)) if (!seen.has(k)) { seen.add(k); keys.push(k) }
  return makeTable(name, source, fmt, keys, recs.map(r => keys.map(k => r[k])), note)
}

const isRecords = (v: any) => Array.isArray(v) && v.length > 0 && v.every(x => x && typeof x === 'object' && !Array.isArray(x))

// у JSON шукає списки однотипних записів і розгортає їх у таблиці, решту показує деревом
function fromJson(file: string, data: any, fmt: string): LocalPart[] {
  const parts: LocalPart[] = []
  const visit = (v: any, path: string, depth: number) => {
    if (depth > 4 || parts.length > 30) return
    if (isRecords(v)) { parts.push(recordsTable(path || file, file, fmt, v, `Список записів ${path || 'кореня'}`)); return }
    if (v && typeof v === 'object' && !Array.isArray(v)) for (const [k, x] of Object.entries(v)) visit(x, path ? `${path}.${k}` : k, depth + 1)
  }
  visit(data, '', 0)
  if (!parts.length || !isRecords(data)) {
    parts.unshift({ summary: { index: 0, name: file, kind: 'tree', source: file, format: fmt, note: 'Структура документа' }, tree: data })
  }
  return parts
}

async function readSheet(file: File, buf: ArrayBuffer, fmt: string): Promise<LocalPart[]> {
  const X: any = await import('xlsx')
  const wb = X.read(buf, { type: 'array', cellDates: true })
  const parts: LocalPart[] = []
  for (const sh of wb.SheetNames) {
    const aoa: any[][] = X.utils.sheet_to_json(wb.Sheets[sh], { header: 1, raw: true, defval: null, blankrows: false })
    if (!aoa.length) continue
    parts.push(makeTable(wb.SheetNames.length > 1 ? `${file.name} / ${sh}` : file.name, file.name, fmt, aoa[0], aoa.slice(1), `Аркуш «${sh}»`))
  }
  return parts
}

function hexDump(b: Uint8Array): PartContent['hex'] {
  const out: NonNullable<PartContent['hex']> = []
  for (let i = 0; i < Math.min(b.length, 1024); i += 16) {
    const s = b.slice(i, i + 16)
    out.push({ offset: i, hex: Array.from(s, x => x.toString(16).padStart(2, '0')).join(' '), ascii: Array.from(s, x => (x >= 32 && x < 127 ? String.fromCharCode(x) : '.')).join('') })
  }
  return out
}

function decode(buf: ArrayBuffer): string | null {
  const b = new Uint8Array(buf.slice(0, 4096))
  if (b.includes(0)) return null
  try { return new TextDecoder('utf-8', { fatal: true }).decode(buf) } catch { /* не UTF-8 */ }
  try { return new TextDecoder('windows-1251').decode(buf) } catch { return null }
}

async function readFile(f: File): Promise<LocalPart[]> {
  const ext = (f.name.split('.').pop() || '').toLowerCase()
  const buf = await f.arrayBuffer()
  const FMT = ext.toUpperCase()
  if (['xlsx', 'xlsm', 'xls', 'ods'].includes(ext)) return readSheet(f, buf, FMT)
  if (['png', 'jpg', 'jpeg', 'gif', 'webp', 'svg', 'bmp'].includes(ext)) {
    const url = await new Promise<string>(res => { const r = new FileReader(); r.onload = () => res(String(r.result)); r.readAsDataURL(f) })
    return [{ summary: { index: 0, name: f.name, kind: 'image', source: f.name, format: FMT, note: 'Зображення', bytes: buf.byteLength }, image: url }]
  }
  const text = decode(buf)
  if (text === null) {
    return [{ summary: { index: 0, name: f.name, kind: 'binary', source: f.name, format: FMT || 'BIN', note: 'Двійковий файл, перші 1024 байти', bytes: buf.byteLength }, hex: hexDump(new Uint8Array(buf)) }]
  }
  const t = text.charCodeAt(0) === 0xfeff ? text.slice(1) : text
  if (ext === 'json') {
    try { return fromJson(f.name, JSON.parse(t), 'JSON') } catch { /* некоректний JSON, далі як текст */ }
  }
  if (ext === 'jsonl' || ext === 'ndjson') {
    try { return fromJson(f.name, t.split(/\r?\n/).filter(l => l.trim()).map(l => JSON.parse(l)), 'JSONL') } catch { /* далі як текст */ }
  }
  if (['csv', 'tsv', 'txt', 'tab', 'dat', ''].includes(ext)) {
    const d = ext === 'tsv' || ext === 'tab' ? '\t' : delimiter(t.slice(0, 20000))
    const grid = parseDelimited(t, d)
    if (grid.length >= 2 && grid[0].length >= 2) {
      const dn = d === '\t' ? 'табуляція' : `«${d}»`
      return [makeTable(f.name, f.name, ext === 'tsv' ? 'TSV' : 'CSV', grid[0], grid.slice(1), `Роздільник ${dn}`)]
    }
  }
  return [{ summary: { index: 0, name: f.name, kind: 'text', source: f.name, format: FMT || 'TXT', note: 'Текст', chars: t.length }, text: t.slice(0, 200_000) }]
}

export async function loadLocal(files: File[], onProgress?: (p: number) => void): Promise<Dataset> {
  const t0 = performance.now()
  const parts: LocalPart[] = []
  for (let i = 0; i < files.length; i++) {
    parts.push(...await readFile(files[i]))
    onProgress?.((i + 1) / files.length)
  }
  if (!parts.length) throw new Error('У файлах не знайдено даних')
  parts.forEach((p, i) => { p.summary.index = i })
  const id = `local-${Date.now().toString(36)}`
  STORE[id] = parts
  const kinds: Record<string, number> = {}
  parts.forEach(p => { kinds[p.summary.kind] = (kinds[p.summary.kind] || 0) + 1 })
  return { id, files: files.map(f => f.name), size: files.reduce((s, f) => s + f.size, 0), read_time: Math.round(performance.now() - t0) / 1000, kinds, parts: parts.map(p => p.summary) }
}

export function localDataset(id: string): Promise<Dataset> {
  const parts = STORE[id]
  if (!parts) return Promise.reject(new Error('Власний датасет зберігається лише до перезавантаження сторінки'))
  return Promise.resolve({ id, files: [...new Set(parts.map(p => p.summary.source))], size: 0, parts: parts.map(p => p.summary) })
}

// ───────── профіль таблиці ─────────

function quantile(sorted: number[], q: number) {
  const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos)
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

function counts(vals: Cell[]) {
  const m = new Map<string, number>()
  for (const v of vals) { const k = String(v); m.set(k, (m.get(k) || 0) + 1) }
  return [...m.entries()].sort((a, b) => b[1] - a[1])
}

function profileColumn(name: string, vals: Cell[]): ColumnProfile {
  const n = vals.length
  const nn = vals.filter(v => v !== null)
  const missing = n - nn.length
  const uniq = new Set(nn.map(v => (typeof v === 'string' ? v : String(v)))).size
  const allNum = nn.length > 0 && nn.every(v => typeof v === 'number')
  const allBool = nn.length > 0 && nn.every(v => typeof v === 'boolean')
  let kind = 'empty'
  if (allBool || (allNum && uniq <= 2 && nn.every(v => v === 0 || v === 1))) kind = 'bool'
  else if (allNum) kind = 'number'
  else if (nn.length) {
    const avg = nn.reduce((s: number, v) => s + String(v).length, 0) / nn.length
    kind = avg > 40 && uniq > 0.5 * nn.length ? 'text' : 'category'
  }
  const out: ColumnProfile = {
    name, kind, dtype: allNum ? 'float64' : allBool ? 'bool' : 'object', missing, missing_pct: n ? Math.round(10000 * missing / n) / 100 : 0,
    unique: uniq, unique_pct: n ? Math.round(10000 * uniq / n) / 100 : 0,
  }
  if (kind === 'number') {
    const x = (nn as number[]).slice().sort((a, b) => a - b)
    const mean = x.reduce((s, v) => s + v, 0) / x.length
    const sd = x.length > 1 ? Math.sqrt(x.reduce((s, v) => s + (v - mean) ** 2, 0) / (x.length - 1)) : 0
    const skew = x.length > 2 && sd > 0 ? (x.length / ((x.length - 1) * (x.length - 2))) * x.reduce((s, v) => s + ((v - mean) / sd) ** 3, 0) : 0
    const q1 = quantile(x, 0.25), med = quantile(x, 0.5), q3 = quantile(x, 0.75), iqr = q3 - q1
    out.stats = { min: x[0], q1, median: med, q3, max: x[x.length - 1], mean, std: sd, skew, zeros: x.filter(v => v === 0).length,
      outliers: iqr > 0 ? x.filter(v => v < q1 - 1.5 * iqr || v > q3 + 1.5 * iqr).length : 0 }
    const bins = Math.min(20, Math.max(5, uniq)), lo = x[0], hi = x[x.length - 1], w = (hi - lo) / bins || 1
    const h = Array.from({ length: bins }, (_, i) => ({ x0: lo + i * w, x1: lo + (i + 1) * w, count: 0 }))
    for (const v of x) h[Math.min(bins - 1, Math.floor((v - lo) / w))].count++
    out.hist = h
    if (uniq <= 12) out.top = counts(x).sort((a, b) => Number(a[0]) - Number(b[0])).map(([value, count]) => ({ value, count }))
  } else if (nn.length) {
    out.top = counts(nn).slice(0, 12).map(([value, count]) => ({ value: value.slice(0, 80), count }))
  }
  if (nn.length) out.sample = nn.slice(0, 5)
  return out
}

function pearson(a: (number | null)[], b: (number | null)[]): number | null {
  let n = 0, sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i]
    if (x === null || y === null) continue
    n++; sa += x; sb += y; saa += x * x; sbb += y * y; sab += x * y
  }
  if (n < 2) return null
  const cov = sab - sa * sb / n, va = saa - sa * sa / n, vb = sbb - sb * sb / n
  return va > 0 && vb > 0 ? Math.round(1000 * cov / Math.sqrt(va * vb)) / 1000 : null
}

function profileTable(columns: string[], rows: Cell[][]): Profile {
  const n = rows.length, m = columns.length
  const cols = columns.map((c, i) => profileColumn(c, rows.map(r => r[i])))
  const kinds: Record<string, number> = {}
  cols.forEach(c => { kinds[c.kind] = (kinds[c.kind] || 0) + 1 })
  const keys = new Set<string>(); let dup = 0
  for (const r of rows) { const k = JSON.stringify(r); if (keys.has(k)) dup++; else keys.add(k) }
  const numIdx = cols.map((c, i) => [c, i] as const).filter(([c]) => c.kind === 'number' || c.kind === 'bool').slice(0, 30)
  let correlation: Profile['correlation'] = null
  if (numIdx.length >= 2) {
    const series = numIdx.map(([, i]) => rows.map(r => { const v = r[i]; return v === null ? null : Number(v) }))
    correlation = { columns: numIdx.map(([c]) => c.name), matrix: series.map((a, x) => series.map((b, y) => (x === y ? 1 : pearson(a, b)))) }
  }
  const missingCells = cols.reduce((s, c) => s + c.missing, 0)
  const warnings: string[] = []
  for (const c of cols) {
    if (c.missing_pct > 50) warnings.push(`Стовпець «${c.name}» порожній на ${c.missing_pct}%`)
    if (c.unique === 1) warnings.push(`Стовпець «${c.name}» має одне значення`)
    if (c.unique === n && n > 20 && (c.kind === 'number' || c.kind === 'category')) warnings.push(`Стовпець «${c.name}» схожий на ідентифікатор (усі значення різні)`)
  }
  if (dup) warnings.push(`Повних дублікатів рядків ${dup}`)
  const bytesUsed = rows.reduce((s, r) => s + r.reduce((t: number, v) => t + (v === null ? 1 : typeof v === 'string' ? v.length * 2 : 8), 0), 0)
  return { rows: n, cols: m, kinds, duplicates: dup, missing_cells: missingCells, missing_pct: n * m ? Math.round(10000 * missingCells / (n * m)) / 100 : 0,
    memory_kb: Math.round(bytesUsed / 102.4) / 10, columns: cols, correlation, warnings: warnings.slice(0, 30) }
}

function suggest(p: Profile): { target: string | null; task: string | null } {
  const names = p.columns.map(c => c.name)
  let cand: string | null = null
  for (const k of ['target', 'label', 'class', 'y', 'outcome', 'result', 'мітка', 'клас', 'ціль']) {
    cand = names.find(nm => { const l = nm.toLowerCase(); return l === k || l.endsWith('_' + k) || l.startsWith(k + '_') }) || null
    if (cand) break
  }
  if (!cand) cand = [...p.columns].reverse().find(c => c.kind === 'bool' || ((c.kind === 'category' || c.kind === 'number') && c.unique >= 2 && c.unique <= 10))?.name || null
  const col = p.columns.find(c => c.name === cand)
  return { target: cand, task: cand ? (col?.kind === 'number' && col.unique > 15 ? 'regression' : 'classification') : null }
}

export function localPart(id: string, i: number): Promise<PartContent> {
  const p = STORE[id]?.[i]
  if (!p) return Promise.reject(new Error('Частину датасету не знайдено, завантажте файл ще раз'))
  if (!p.content) {
    const c: PartContent = { ...p.summary }
    if (p.summary.kind === 'table') { c.profile = profileTable(p.columns!, p.rows!); c.suggest = suggest(c.profile) }
    if (p.tree !== undefined) c.tree = p.tree
    if (p.text !== undefined) c.text = p.text
    if (p.image) c.image = p.image
    if (p.hex) c.hex = p.hex
    p.content = c
  }
  return Promise.resolve(p.content)
}

export function localRows(id: string, i: number, prm: { offset: number; limit: number; sort?: string; desc?: boolean; q?: string }): Promise<Rows> {
  const p = STORE[id]?.[i]
  if (!p || p.summary.kind !== 'table') return Promise.reject(new Error('Частина не є таблицею'))
  let idx = p.rows!.map((_, k) => k)
  if (prm.q) { const q = prm.q.toLowerCase(); idx = idx.filter(k => p.rows![k].some(v => v !== null && String(v).toLowerCase().includes(q))) }
  if (prm.sort) {
    const c = p.columns!.indexOf(prm.sort)
    if (c >= 0) idx.sort((a, b) => {
      const x = p.rows![a][c], y = p.rows![b][c]
      const r = x === null ? 1 : y === null ? -1 : typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y), 'uk')
      return prm.desc ? -r : r
    })
  }
  const page = idx.slice(prm.offset, prm.offset + Math.min(500, prm.limit))
  return Promise.resolve({ total: idx.length, offset: prm.offset, columns: p.columns!, rows: page.map(k => p.rows![k]), index: page })
}

