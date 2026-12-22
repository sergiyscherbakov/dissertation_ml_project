/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useState } from 'react'
import { Loader2, Filter, X, Download, Columns3, Search } from 'lucide-react'
import { api, fmt, type Dataset, type Rows } from '../api'

// Перегляд усіх таблиць датасету з фільтрами, сортуванням, вибором стовпців і вивантаженням у CSV

type Op = 'contains' | 'eq' | 'gte' | 'lte' | 'between' | 'empty' | 'filled'
interface F { col: string; op: Op; a: string; b: string }
const OPS: { v: Op; l: string; num?: boolean }[] = [
  { v: 'contains', l: 'містить' }, { v: 'eq', l: 'дорівнює' }, { v: 'gte', l: 'не менше', num: true }, { v: 'lte', l: 'не більше', num: true },
  { v: 'between', l: 'від — до', num: true }, { v: 'empty', l: 'порожнє' }, { v: 'filled', l: 'заповнене' },
]
const PAGE = 50
const toNum = (s: string) => Number(String(s).replace(',', '.'))

async function loadAll(dsId: string, idx: number): Promise<Rows> {
  const first = await api.rows(dsId, idx, { offset: 0, limit: 500 })
  if (first.rows.length >= first.total) return first
  const all = { ...first, rows: [...first.rows], index: [...first.index] }
  while (all.rows.length < first.total) {
    const nx = await api.rows(dsId, idx, { offset: all.rows.length, limit: 500 })
    if (!nx.rows.length) break
    all.rows.push(...nx.rows); all.index.push(...nx.index)
  }
  return all
}

export default function DataView({ ds: given }: { ds: Dataset | null }) {
  const [ds, setDs] = useState<Dataset | null>(given)
  const [part, setPart] = useState<number | null>(null)
  const [data, setData] = useState<Rows | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [q, setQ] = useState('')
  const [filters, setFilters] = useState<F[]>([])
  const [sort, setSort] = useState<{ col: number; desc: boolean } | null>(null)
  const [page, setPage] = useState(0)
  const [visible, setVisible] = useState<string[] | null>(null)
  const [pick, setPick] = useState(false)
  const [colQ, setColQ] = useState('')

  useEffect(() => { if (!ds) api.demo().then(setDs).catch(e => setErr(e.message)) }, [ds])
  const tables = (ds?.parts || []).filter(p => p.kind === 'table')
  useEffect(() => { if (part === null && tables.length) setPart(tables[0].index) }, [tables, part])
  useEffect(() => {
    if (!ds || part === null) return
    setBusy(true); setData(null); setFilters([]); setQ(''); setSort(null); setPage(0); setVisible(null)
    loadAll(ds.id, part).then(d => { setData(d); setVisible(d.columns.slice(0, 14)) }).catch(e => setErr(e.message)).finally(() => setBusy(false))
  }, [ds, part])

  const numeric = useMemo(() => {
    if (!data) return {} as Record<string, boolean>
    return Object.fromEntries(data.columns.map((c, j) => {
      const vals = data.rows.slice(0, 2000).map(r => r[j]).filter(v => v !== null && v !== '')
      return [c, vals.length > 0 && vals.every(v => typeof v === 'number')]
    }))
  }, [data])

  const filtered = useMemo(() => {
    if (!data) return [] as number[]
    const ci = Object.fromEntries(data.columns.map((c, j) => [c, j]))
    const qq = q.trim().toLowerCase()
    let idx = data.rows.map((_, i) => i)
    if (qq) idx = idx.filter(i => data.rows[i].some(v => v !== null && String(v).toLowerCase().includes(qq)))
    for (const f of filters) {
      const j = ci[f.col]; if (j === undefined) continue
      idx = idx.filter(i => {
        const v = data.rows[i][j]
        const empty = v === null || v === ''
        switch (f.op) {
          case 'empty': return empty
          case 'filled': return !empty
          case 'contains': return f.a === '' || (!empty && String(v).toLowerCase().includes(f.a.toLowerCase()))
          case 'eq': return f.a === '' || (!empty && (numeric[f.col] ? Number(v) === toNum(f.a) : String(v).toLowerCase() === f.a.toLowerCase()))
          case 'gte': return f.a === '' || (!empty && Number(v) >= toNum(f.a))
          case 'lte': return f.a === '' || (!empty && Number(v) <= toNum(f.a))
          case 'between': return !empty && (f.a === '' || Number(v) >= toNum(f.a)) && (f.b === '' || Number(v) <= toNum(f.b))
        }
        return true
      })
    }
    if (sort) {
      const j = sort.col
      idx.sort((a, b) => {
        const x = data.rows[a][j], y = data.rows[b][j]
        const r = x === null ? 1 : y === null ? -1 : typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y), 'uk')
        return sort.desc ? -r : r
      })
    }
    return idx
  }, [data, q, filters, sort, numeric])

  useEffect(() => { setPage(0) }, [q, filters, sort])

  if (err) return <div className="alert err">{err}</div>
  if (!ds) return <div className="empty"><Loader2 className="spin" /></div>
  const cols = data ? data.columns : []
  const vis = (visible || []).filter(c => cols.includes(c))
  const vj = vis.map(c => cols.indexOf(c))
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE))
  const upd = (i: number, k: keyof F, v: string) => setFilters(fs => fs.map((f, j) => (j === i ? { ...f, [k]: v } : f)))

  const exportCsv = () => {
    if (!data) return
    const qv = (v: any) => (v === null ? '' : /[;"\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v))
    const lines = [data.columns.join(';'), ...filtered.map(i => data.rows[i].map(qv).join(';'))]
    const a = document.createElement('a')
    a.href = URL.createObjectURL(new Blob(['﻿' + lines.join('\n')], { type: 'text/csv;charset=utf-8' }))
    a.download = `${tables.find(t => t.index === part)?.name || 'data'}-filtered.csv`
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000)
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Перегляд даних</h1>
          <p>Усі таблиці датасету. Шукайте по всіх стовпцях, додавайте фільтри за будь-яким стовпцем, сортуйте кліком на заголовок
            і вивантажуйте відфільтровані рядки в CSV.</p>
        </div>
      </div>
      <div className="seg" style={{ marginBottom: 16, flexWrap: 'wrap' }}>
        {tables.map(t => <button key={t.index} className={part === t.index ? 'active' : ''} onClick={() => setPart(t.index)}>{t.name} · {fmt(t.rows)} × {t.cols}</button>)}
      </div>
      {busy || !data ? <div className="empty"><Loader2 className="spin" /></div> : <>
        <div className="card">
          <div className="row" style={{ gap: 10, flexWrap: 'wrap' }}>
            <div className="row" style={{ flex: '1 1 260px', gap: 8 }}><Search size={18} />
              <input className="input" placeholder="Пошук по всіх стовпцях" value={q} onChange={e => setQ(e.target.value)} style={{ flex: 1, minWidth: 0 }} /></div>
            <button className="btn" onClick={() => setFilters(fs => [...fs, { col: cols[0], op: 'contains', a: '', b: '' }])}><Filter size={18} /> Додати фільтр</button>
            <button className="btn" onClick={() => setPick(p => !p)}><Columns3 size={18} /> Стовпці ({vis.length} з {cols.length})</button>
            <button className="btn primary" onClick={exportCsv} disabled={!filtered.length}><Download size={18} /> CSV ({fmt(filtered.length)})</button>
          </div>
          {filters.map((f, i) => {
            const isNum = numeric[f.col]
            return (
              <div key={i} className="row" style={{ gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
                <select className="input" value={f.col} onChange={e => upd(i, 'col', e.target.value)} style={{ flex: '1 1 220px', minWidth: 0 }}>
                  {cols.map(c => <option key={c} value={c}>{c}</option>)}
                </select>
                <select className="input" value={f.op} onChange={e => upd(i, 'op', e.target.value)} style={{ flex: '0 1 160px' }}>
                  {OPS.filter(o => !o.num || isNum).map(o => <option key={o.v} value={o.v}>{o.l}</option>)}
                </select>
                {!['empty', 'filled'].includes(f.op) && <input className="input" value={f.a} onChange={e => upd(i, 'a', e.target.value)} placeholder={f.op === 'between' ? 'від' : 'значення'} style={{ flex: '1 1 140px', minWidth: 0 }} />}
                {f.op === 'between' && <input className="input" value={f.b} onChange={e => upd(i, 'b', e.target.value)} placeholder="до" style={{ flex: '1 1 140px', minWidth: 0 }} />}
                <button className="btn" onClick={() => setFilters(fs => fs.filter((_, j) => j !== i))} title="Прибрати фільтр"><X size={18} /></button>
              </div>
            )
          })}
          {pick && <div style={{ marginTop: 12 }}>
            <div className="row" style={{ gap: 8, marginBottom: 8, flexWrap: 'wrap' }}>
              <input className="input" placeholder="Знайти стовпець" value={colQ} onChange={e => setColQ(e.target.value)} style={{ flex: '1 1 200px', minWidth: 0 }} />
              <button className="btn" onClick={() => setVisible(cols)}>Усі</button>
              <button className="btn" onClick={() => setVisible(cols.slice(0, 14))}>Перші 14</button>
              <button className="btn" onClick={() => setVisible([])}>Жодного</button>
            </div>
            <div className="row" style={{ gap: 6, maxHeight: 200, overflowY: 'auto' }}>
              {cols.filter(c => c.toLowerCase().includes(colQ.toLowerCase())).map(c => (
                <button key={c} className={`chip ${vis.includes(c) ? 'blue' : ''}`} style={{ cursor: 'pointer' }}
                  onClick={() => setVisible(v => (v || []).includes(c) ? (v || []).filter(x => x !== c) : [...(v || []), c])}>{c}</button>))}
            </div>
          </div>}
        </div>
        <div className="row" style={{ margin: '14px 0 8px', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
          <span className="note">Знайдено {fmt(filtered.length)} з {fmt(data.rows.length)} рядків</span>
          <div className="row" style={{ gap: 6 }}>
            <button className="btn" disabled={page === 0} onClick={() => setPage(p => p - 1)}>‹</button>
            <span>сторінка {page + 1} з {pages}</span>
            <button className="btn" disabled={page >= pages - 1} onClick={() => setPage(p => p + 1)}>›</button>
          </div>
        </div>
        <div className="table-wrap" style={{ maxHeight: 640 }}>
          <table className="data"><thead><tr><th>№</th>{vis.map((c, k) => (
            <th key={c} style={{ cursor: 'pointer' }} onClick={() => setSort(s => s && s.col === vj[k] ? (s.desc ? null : { col: vj[k], desc: true }) : { col: vj[k], desc: false })}>
              {c} {sort?.col === vj[k] ? (sort.desc ? '↓' : '↑') : ''}</th>))}</tr></thead>
            <tbody>{filtered.slice(page * PAGE, page * PAGE + PAGE).map(i => (
              <tr key={i}><td className="num">{data.index[i]}</td>{vj.map(j => {
                const v = data.rows[i][j]
                return <td key={j} className={typeof v === 'number' ? 'num' : ''}>{v === null || v === '' ? <span className="note">—</span> : typeof v === 'number' ? fmt(v) : String(v)}</td>
              })}</tr>))}</tbody>
          </table>
        </div>
      </>}
    </>
  )
}
