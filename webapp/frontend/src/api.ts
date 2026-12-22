/* eslint-disable @typescript-eslint/no-explicit-any */
export type Kind = 'table' | 'tree' | 'text' | 'binary' | 'image'

export interface PartSummary {
  index: number; name: string; kind: Kind; source: string; format: string; note: string
  rows?: number; cols?: number; chars?: number; bytes?: number
}
export interface Dataset { id: string; files: string[]; size: number; read_time?: number; kinds?: Record<string, number>; parts: PartSummary[] }

export interface ColumnProfile {
  name: string; kind: string; dtype: string; missing: number; missing_pct: number; unique: number; unique_pct: number
  stats?: Record<string, number | string | null>; hist?: { x0?: number; x1?: number; label?: string; count: number }[]
  top?: { value: string; count: number }[]; sample?: any[]
}
export interface Profile {
  rows: number; cols: number; kinds: Record<string, number>; duplicates: number | null; missing_cells: number; missing_pct: number
  memory_kb: number; columns: ColumnProfile[]; correlation: { columns: string[]; matrix: (number | null)[][] } | null; warnings: string[]
}
export interface PartContent extends PartSummary {
  profile?: Profile; suggest?: { target: string | null; task: string | null }; tree?: any; text?: string; image?: string
  hex?: { offset: number; hex: string; ascii: string }[]; meta?: any
}
export interface Rows { total: number; offset: number; columns: string[]; rows: any[][]; index: (number | string)[] }

export interface Stage { id: string; title: string; status: string; started: number | null; finished: number | null; details: any }
export interface LogLine { t: number; level: string; msg: string }
export interface Epoch {
  epoch: number; train_loss?: number; val_loss?: number; train_metric?: number; val_metric?: number; metric?: string
  grad_norm?: number; time?: number; share?: Record<string, number>[]; prior?: Record<string, number>[]
}
export interface RunState {
  id: string; status: string; error: string | null; target: string | null; task: string | null; part: string
  stages: Stage[]; logs: LogLine[]; log_total: number; epochs: Epoch[]; epoch_total: number; result: any; elapsed: number
}

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `Помилка ${r.status}`
    try { const b = await r.json(); msg = b.detail || msg } catch { /* відповідь без тіла */ }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg))
  }
  return r.json()
}

export const api = {
  health: () => fetch('/api/health').then(j<any>),
  upload: (files: File[], onProgress?: (p: number) => void) => new Promise<Dataset>((resolve, reject) => {
    const fd = new FormData()
    files.forEach(f => fd.append('files', f, f.name))
    const x = new XMLHttpRequest()
    x.open('POST', '/api/datasets')
    x.upload.onprogress = e => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total) }
    x.onload = () => {
      try {
        const b = JSON.parse(x.responseText)
        if (x.status >= 400) reject(new Error(b.detail || `Помилка ${x.status}`)); else resolve(b)
      } catch { reject(new Error('Сервер повернув некоректну відповідь')) }
    }
    x.onerror = () => reject(new Error('Сервер недоступний. Запустіть webapp\\start.cmd'))
    x.send(fd)
  }),
  part: (ds: string, i: number) => fetch(`/api/datasets/${ds}/parts/${i}`).then(j<PartContent>),
  rows: (ds: string, i: number, p: { offset: number; limit: number; sort?: string; desc?: boolean; q?: string }) => {
    const u = new URLSearchParams({ offset: String(p.offset), limit: String(p.limit) })
    if (p.sort) u.set('sort', p.sort)
    if (p.desc) u.set('desc', 'true')
    if (p.q) u.set('q', p.q)
    return fetch(`/api/datasets/${ds}/parts/${i}/rows?${u}`).then(j<Rows>)
  },
  startRun: (cfg: any) => fetch('/api/runs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) }).then(j<{ id: string }>),
  run: (id: string, sinceLog: number, sinceEpoch: number) => fetch(`/api/runs/${id}?since_log=${sinceLog}&since_epoch=${sinceEpoch}`).then(j<RunState>),
  cancel: (id: string) => fetch(`/api/runs/${id}/cancel`, { method: 'POST' }).then(j<any>),
  eesRoles: () => fetch('/api/ees/roles').then(j<{ role: string; label: string }[]>),
  research: () => fetch('/api/research').then(j<any>),
}

export const fmt = (v: any, d = 4): string => {
  if (v === null || v === undefined || v === '') return '—'
  if (typeof v === 'number') {
    if (!isFinite(v)) return '—'
    if (Number.isInteger(v)) return v.toLocaleString('uk-UA')
    return v.toLocaleString('uk-UA', { maximumFractionDigits: d, minimumFractionDigits: Math.min(d, 2) })
  }
  return String(v)
}
export const bytes = (n: number) => n < 1024 ? `${n} Б` : n < 1048576 ? `${(n / 1024).toFixed(1)} КБ` : `${(n / 1048576).toFixed(1)} МБ`
export const metricLabel: Record<string, string> = {
  auc_roc: 'AUC-ROC', f1: 'F1', accuracy: 'Accuracy', precision: 'Precision', recall: 'Recall', r2: 'R²', rmse: 'RMSE', mae: 'MAE', time: 'Час, с',
}
export const kindLabel: Record<string, string> = {
  number: 'Число', category: 'Категорія', bool: 'Логічний', datetime: 'Дата', text: 'Текст', nested: 'Вкладений', empty: 'Порожній',
}
export const PALETTE = ['var(--c1)', 'var(--c2)', 'var(--c3)', 'var(--c4)', 'var(--c5)', 'var(--c6)']
export const HEX = ['#1f4fd8', '#e8590c', '#12a150', '#8b3fd9', '#d6336c', '#0b8fa8', '#c47a00', '#5c6b8a', '#2f9e44', '#9c36b5', '#1971c2', '#e03131']
