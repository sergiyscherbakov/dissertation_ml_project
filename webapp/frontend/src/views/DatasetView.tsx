/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState } from 'react'
import { Table2, FolderTree, FileText, Binary, Image as ImageIcon, ArrowRight, Search, ChevronLeft, ChevronRight, AlertTriangle, Loader2, ArrowUpDown } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { api, fmt, bytes, kindLabel, type Dataset, type PartContent, type Rows, type ColumnProfile } from '../api'

const ICONS: Record<string, React.ReactNode> = {
  table: <Table2 size={20} />, tree: <FolderTree size={20} />, text: <FileText size={20} />, binary: <Binary size={20} />, image: <ImageIcon size={20} />,
}
const KIND_UA: Record<string, string> = { table: 'Таблиця', tree: 'Дерево', text: 'Текст', binary: 'Двійковий', image: 'Зображення' }

export default function DatasetView({ ds, partIdx, setPartIdx, onNext }: { ds: Dataset; partIdx: number; setPartIdx: (i: number) => void; onNext?: () => void }) {
  const [content, setContent] = useState<PartContent | null>(null)
  const [tab, setTab] = useState<'rows' | 'columns' | 'corr' | 'quality'>('rows')
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const part = ds.parts[partIdx]

  useEffect(() => {
    setLoading(true); setErr(null)
    api.part(ds.id, partIdx).then(setContent).catch(e => setErr(e.message)).finally(() => setLoading(false))
  }, [ds.id, partIdx])

  const tables = ds.parts.filter(p => p.kind === 'table')
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Зміст датасету</h1>
          <p>Файли {ds.files.join(', ')} ({bytes(ds.size)}). Знайдено частин {ds.parts.length}, з них таблиць {tables.length}.
            Оберіть частину ліворуч, щоб переглянути рядки, профіль стовпців, кореляції і якість даних.</p>
        </div>
        {tables.length > 0 && onNext && <button className="btn primary big" onClick={onNext}>Налаштувати аналіз <ArrowRight size={20} /></button>}
      </div>
      <div className="grid" style={{ gridTemplateColumns: ds.parts.length > 1 ? 'minmax(240px, 300px) minmax(0, 1fr)' : 'minmax(0, 1fr)' }}>
        {ds.parts.length > 1 && <div className="card" style={{ padding: 16 }}>
          <h3 style={{ margin: '4px 6px 14px' }}>Структура</h3>
          <div className="parts">
            {ds.parts.map(p => (
              <button key={p.index} className={`part-item ${p.index === partIdx ? 'active' : ''}`} onClick={() => setPartIdx(p.index)}>
                <span className="ico">{ICONS[p.kind]}</span>
                <span style={{ minWidth: 0 }}>
                  <b title={p.name}>{p.name}</b>
                  <small>{KIND_UA[p.kind]} · {p.format}{p.rows !== undefined ? ` · ${fmt(p.rows)} × ${p.cols}` : ''}</small>
                </span>
              </button>
            ))}
          </div>
        </div>}
        <div style={{ minWidth: 0 }}>
          <div className="card">
            <div className="card-head">
              <div>
                <h2>{part.name}</h2>
                <p>{part.source} · {part.format}{part.note ? ` · ${part.note}` : ''}</p>
              </div>
              {part.kind === 'table' && (
                <div className="seg">
                  {(['rows', 'columns', 'corr', 'quality'] as const).map(t => (
                    <button key={t} className={tab === t ? 'active' : ''} onClick={() => setTab(t)}>
                      {{ rows: 'Рядки', columns: 'Стовпці', corr: 'Кореляції', quality: 'Якість' }[t]}
                    </button>
                  ))}
                </div>
              )}
            </div>
            {loading && <div className="empty"><Loader2 className="spin" /> Профілювання</div>}
            {err && <div className="alert err"><AlertTriangle />{err}</div>}
            {!loading && content && content.index === partIdx && (
              <>
                {content.kind === 'table' && content.profile && <TableSummary c={content} />}
                {content.kind === 'table' && tab === 'rows' && <RowsTable ds={ds.id} idx={partIdx} />}
                {content.kind === 'table' && tab === 'columns' && content.profile && <Columns cols={content.profile.columns} />}
                {content.kind === 'table' && tab === 'corr' && <Corr c={content} />}
                {content.kind === 'table' && tab === 'quality' && <Quality c={content} />}
                {content.kind === 'tree' && <div className="tree"><TreeNode k={null} v={content.tree} depth={0} /></div>}
                {content.kind === 'text' && <pre className="text">{content.text}</pre>}
                {content.kind === 'image' && <img src={content.image} alt={content.name} style={{ maxWidth: '100%', borderRadius: 12 }} />}
                {content.kind === 'binary' && <Hex rows={content.hex || []} />}
              </>
            )}
          </div>
        </div>
      </div>
    </>
  )
}

function TableSummary({ c }: { c: PartContent }) {
  const p = c.profile!
  return (
    <div className="grid" style={{ marginBottom: 20, gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))' }}>
      <div className="stat"><div className="label">Рядків</div><div className="value">{fmt(p.rows)}</div></div>
      <div className="stat"><div className="label">Стовпців</div><div className="value">{p.cols}</div>
        <div className="sub">{Object.entries(p.kinds).map(([k, v]) => `${kindLabel[k] || k} ${v}`).join(', ')}</div></div>
      <div className="stat"><div className="label">Пропуски</div><div className="value">{fmt(p.missing_pct, 2)}%</div><div className="sub">клітинок {fmt(p.missing_cells)}</div></div>
      <div className="stat"><div className="label">Дублікати рядків</div><div className="value">{fmt(p.duplicates ?? 0)}</div><div className="sub">пам'ять {fmt(p.memory_kb, 1)} КБ</div></div>
    </div>
  )
}

function RowsTable({ ds, idx }: { ds: string; idx: number }) {
  const [data, setData] = useState<Rows | null>(null)
  const [offset, setOffset] = useState(0)
  const [q, setQ] = useState('')
  const [qq, setQq] = useState('')
  const [sort, setSort] = useState<{ col?: string; desc: boolean }>({ desc: false })
  const limit = 50
  useEffect(() => { const t = setTimeout(() => { setQq(q); setOffset(0) }, 350); return () => clearTimeout(t) }, [q])
  useEffect(() => { api.rows(ds, idx, { offset, limit, sort: sort.col, desc: sort.desc, q: qq }).then(setData).catch(() => setData(null)) }, [ds, idx, offset, sort, qq])
  if (!data) return <div className="empty"><Loader2 className="spin" /></div>
  return (
    <>
      <div className="row" style={{ marginBottom: 14 }}>
        <div className="row" style={{ position: 'relative' }}>
          <Search size={18} style={{ position: 'absolute', left: 12, color: 'var(--muted)' }} />
          <input className="search" style={{ paddingLeft: 38, minWidth: 320 }} placeholder="Пошук у всіх стовпцях" value={q} onChange={e => setQ(e.target.value)} />
        </div>
        <span className="spacer" />
        <span className="note">Рядки {fmt(data.total ? offset + 1 : 0)} до {fmt(Math.min(offset + limit, data.total))} з {fmt(data.total)}</span>
        <button className="btn" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - limit))}><ChevronLeft size={18} /></button>
        <button className="btn" disabled={offset + limit >= data.total} onClick={() => setOffset(offset + limit)}><ChevronRight size={18} /></button>
      </div>
      <div className="table-wrap">
        <table className="data">
          <thead><tr><th>№</th>{data.columns.map(c => (
            <th key={c} onClick={() => setSort(s => ({ col: c, desc: s.col === c ? !s.desc : false }))}>
              {c} {sort.col === c ? (sort.desc ? '↓' : '↑') : <ArrowUpDown size={13} style={{ opacity: .35 }} />}
            </th>))}</tr></thead>
          <tbody>
            {data.rows.map((r, i) => (
              <tr key={i}><td className="idx">{data.index[i]}</td>
                {r.map((v, j) => <td key={j} className={v === null ? 'null' : typeof v === 'number' ? 'num' : ''} title={v === null ? '' : String(v)}>{v === null ? 'порожньо' : typeof v === 'number' ? fmt(v) : String(v)}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function Columns({ cols }: { cols: ColumnProfile[] }) {
  return (
    <div className="cols">
      {cols.map(c => (
        <div className="col-card" key={c.name}>
          <div className="row"><h4 title={c.name} style={{ flex: 1, minWidth: 0 }}>{c.name}</h4><span className="chip blue">{kindLabel[c.kind] || c.kind}</span></div>
          {c.hist && c.hist.length > 0 && (
            <div style={{ height: 110, marginTop: 10 }}>
              <ResponsiveContainer>
                <BarChart data={c.hist.map(h => ({ ...h, name: h.label ?? fmt(h.x0, 2) }))} margin={{ top: 4, right: 0, left: 0, bottom: 0 }}>
                  <XAxis dataKey="name" hide /><YAxis hide /><Tooltip formatter={(v: number) => [fmt(v), 'Кількість']} />
                  <Bar dataKey="count" fill="var(--c1)" radius={[3, 3, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
          {!c.hist && c.top && (
            <div style={{ marginTop: 10, display: 'flex', flexDirection: 'column', gap: 6 }}>
              {c.top.slice(0, 5).map(t => {
                const max = c.top![0].count
                return (<div key={t.value}><div className="row" style={{ fontSize: '.9rem' }}><span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{t.value}</span><b>{fmt(t.count)}</b></div>
                  <div className="bar"><i style={{ width: `${(100 * t.count) / max}%`, background: 'var(--c4)' }} /></div></div>)
              })}
            </div>
          )}
          <div className="kv">
            <span>Пропуски</span><span>{fmt(c.missing)} ({fmt(c.missing_pct, 1)}%)</span>
            <span>Унікальних</span><span>{fmt(c.unique)}</span>
            {c.stats && Object.entries(c.stats).filter(([k]) => ['min', 'median', 'mean', 'max', 'std', 'outliers'].includes(k)).map(([k, v]) => (
              <Frag key={k} a={{ min: 'Мінімум', median: 'Медіана', mean: 'Середнє', max: 'Максимум', std: 'СКВ', outliers: 'Викиди' }[k] || k} b={fmt(v, 3)} />
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}
const Frag = ({ a, b }: { a: string; b: string }) => <><span>{a}</span><span>{b}</span></>

function Corr({ c }: { c: PartContent }) {
  const corr = c.profile?.correlation
  if (!corr) return <div className="empty">Для кореляцій потрібно щонайменше два числові стовпці</div>
  const n = corr.columns.length
  const cell = Math.max(22, Math.min(44, Math.floor(760 / n)))
  const color = (v: number | null) => {
    if (v === null) return 'var(--surface-2)'
    const a = Math.abs(v)
    return v >= 0 ? `rgba(31,79,216,${a})` : `rgba(232,89,12,${a})`
  }
  return (
    <div style={{ overflow: 'auto' }}>
      <p className="note" style={{ marginBottom: 12 }}>Коефіцієнт Пірсона. Синій колір додатна залежність, помаранчевий від'ємна, насиченість відповідає силі зв'язку.</p>
      <svg width={180 + n * cell} height={180 + n * cell}>
        {corr.columns.map((col, i) => (
          <g key={col}>
            <text x={172} y={180 + i * cell + cell / 2 + 5} textAnchor="end" fontSize={13} fill="var(--text-2)">{col.length > 22 ? col.slice(0, 21) + '…' : col}</text>
            <text transform={`translate(${180 + i * cell + cell / 2 + 4}, 172) rotate(-55)`} fontSize={13} fill="var(--text-2)">{col.length > 22 ? col.slice(0, 21) + '…' : col}</text>
            {corr.matrix[i].map((v, j) => (
              <g key={j}>
                <rect x={180 + j * cell} y={180 + i * cell} width={cell - 2} height={cell - 2} rx={4} fill={color(v)}><title>{`${col} × ${corr.columns[j]} = ${fmt(v, 3)}`}</title></rect>
                {cell >= 38 && <text x={180 + j * cell + cell / 2 - 1} y={180 + i * cell + cell / 2 + 4} textAnchor="middle" fontSize={11} fill={v !== null && Math.abs(v) > .5 ? '#fff' : 'var(--text)'}>{v === null ? '' : v.toFixed(2)}</text>}
              </g>
            ))}
          </g>
        ))}
      </svg>
    </div>
  )
}

function Quality({ c }: { c: PartContent }) {
  const p = c.profile!
  const miss = [...p.columns].sort((a, b) => b.missing_pct - a.missing_pct).slice(0, 25)
  return (
    <div className="grid g2">
      <div>
        <h3 style={{ marginBottom: 12 }}>Попередження</h3>
        {p.warnings.length === 0 ? <div className="alert ok">Явних проблем якості не виявлено</div> :
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>{p.warnings.map(w => <div key={w} className="alert"><AlertTriangle size={20} />{w}</div>)}</div>}
        {c.suggest?.target && <div className="alert info mt">Запропонований цільовий стовпець «{c.suggest.target}», задача {c.suggest.task === 'regression' ? 'регресія' : 'класифікація'}</div>}
      </div>
      <div>
        <h3 style={{ marginBottom: 12 }}>Пропуски за стовпцями, %</h3>
        <div style={{ height: Math.max(220, miss.length * 26) }}>
          <ResponsiveContainer>
            <BarChart data={miss} layout="vertical" margin={{ left: 20, right: 20 }}>
              <XAxis type="number" domain={[0, 100]} /><YAxis type="category" dataKey="name" width={200} tick={{ fontSize: 13 }} />
              <Tooltip formatter={(v: number) => [`${fmt(v, 2)}%`, 'Пропуски']} />
              <Bar dataKey="missing_pct" fill="var(--c2)" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  )
}

function TreeNode({ k, v, depth }: { k: string | null; v: any; depth: number }) {
  const [open, setOpen] = useState(depth < 2)
  const isObj = v && typeof v === 'object'
  const label = k !== null ? <span className="key">{k}</span> : null
  if (!isObj) {
    const cls = typeof v === 'number' ? 'num' : typeof v === 'string' ? 'str' : ''
    return <div>{label}{label && ' '}<span className={cls}>{typeof v === 'string' ? `"${v}"` : String(v)}</span></div>
  }
  const entries = Array.isArray(v) ? v.map((x, i) => [String(i), x]) : Object.entries(v)
  return (
    <div>
      <span className="tog" onClick={() => setOpen(!open)}>{open ? '▾' : '▸'} </span>{label}
      <span className="tog" onClick={() => setOpen(!open)}> {Array.isArray(v) ? `[${entries.length}]` : `{${entries.length}}`}</span>
      {open && <div className="node">{entries.map(([kk, vv]) => <TreeNode key={kk} k={kk} v={vv} depth={depth + 1} />)}</div>}
    </div>
  )
}

function Hex({ rows }: { rows: { offset: number; hex: string; ascii: string }[] }) {
  return <pre className="text">{rows.map(r => `${r.offset.toString(16).padStart(6, '0')}  ${r.hex.padEnd(48)}  ${r.ascii}`).join('\n')}</pre>
}
