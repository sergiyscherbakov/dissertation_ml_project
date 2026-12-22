/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useRef, useState } from 'react'
import { Check, X, Loader2, Circle, Square, ChevronDown, ChevronRight, ArrowRight, Terminal } from 'lucide-react'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, CartesianGrid } from 'recharts'
import { api, fmt, metricLabel, kindLabel, type RunState, type Stage } from '../api'
import type { Page } from '../App'

export default function PipelineView({ run, onOpen }: { run: RunState; onOpen: (p: Page) => void }) {
  const [open, setOpen] = useState<Record<string, boolean>>({})
  const con = useRef<HTMLDivElement>(null)
  useEffect(() => { if (con.current) con.current.scrollTop = con.current.scrollHeight }, [run.logs.length])
  const done = run.stages.filter(s => s.status === 'done').length
  const cur = run.stages.find(s => s.status === 'running')
  const metric = run.epochs[0]?.metric
  const fin = run.status === 'done'
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Конвеєр обробки</h1>
          <p>Таблиця «{run.part}», {run.target ? <>ціль «{run.target}», {run.task === 'regression' ? 'регресія' : 'класифікація'}</> : 'аналіз без учителя'}.
            Кожен етап показує, що саме зроблено з даними. Натисніть на етап, щоб розгорнути подробиці.</p>
        </div>
        <div className="row">
          {run.status === 'running' && <button className="btn danger" onClick={() => api.cancel(run.id)}><Square size={18} /> Зупинити</button>}
          {run.status === 'done' && <button className="btn primary big" onClick={() => onOpen('results')}>Результати і EES <ArrowRight size={20} /></button>}
        </div>
      </div>
      <div className="grid g4" style={{ marginBottom: 20 }}>
        <div className="stat accent"><div className="label">Стан</div><div className="value" style={{ fontSize: '1.5rem' }}>
          {{ running: 'Виконується', done: 'Завершено', error: 'Помилка', cancelled: 'Зупинено', queued: 'У черзі' }[run.status] || run.status}</div>
          <div className="sub">{cur ? cur.title : `Етапів ${done} з ${run.stages.length}`}</div></div>
        <div className="stat"><div className="label">Прогрес</div><div className="value">{Math.round((100 * done) / run.stages.length)}%</div>
          <div className="progress mt" style={{ marginTop: 8 }}><i style={{ width: `${(100 * done) / run.stages.length}%` }} /></div></div>
        <div className="stat"><div className="label">Час</div><div className="value">{fmt(run.elapsed, 1)} с</div><div className="sub">записів журналу {run.log_total}</div></div>
        <div className="stat"><div className="label">Епох моделі</div><div className="value">{run.epoch_total}</div>
          <div className="sub">{!run.epochs.length ? 'навчання ще не почалось' : !fin ? 'метрики з\'являться після завершення' : metric ? `${metricLabel[metric] || metric} на валідації ${fmt(run.epochs[run.epochs.length - 1].val_metric)}` : ''}</div></div>
      </div>
      {run.error && <div className="alert err" style={{ marginBottom: 20 }}><X />{run.error}</div>}
      <div className="grid pipe">
        <div className="card">
          <h2 style={{ marginBottom: 18 }}>Етапи</h2>
          <div className="timeline">
            {run.stages.map((s, i) => {
              const isOpen = open[s.id] ?? (s.status === 'running' || (s.status === 'done' && ['clean', 'ees', 'graph', 'baseline', 'gnn'].includes(s.id)))
              return (
                <div key={s.id} className={`tl-item ${s.status}`}>
                  <div className="tl-rail">
                    <div className="tl-dot">{s.status === 'done' ? <Check size={20} /> : s.status === 'running' ? <Loader2 size={20} className="spin" /> : s.status === 'error' ? <X size={20} /> : <Circle size={10} />}</div>
                    {i < run.stages.length - 1 && <div className="tl-line" />}
                  </div>
                  <div className="tl-body">
                    <div className="tl-title" onClick={() => setOpen(o => ({ ...o, [s.id]: !isOpen }))}>
                      {isOpen ? <ChevronDown size={18} /> : <ChevronRight size={18} />}{i + 1}. {s.title}
                      <span className="time">{s.finished !== null && s.started !== null ? `${fmt(s.finished - s.started, 2)} с` : s.status === 'running' ? 'виконується' : ''}</span>
                    </div>
                    {isOpen && (s.status === 'done' || s.status === 'running') && <div className="tl-detail"><StageDetail s={s} run={run} onOpen={onOpen} /></div>}
                  </div>
                </div>
              )
            })}
          </div>
        </div>
        <div style={{ minWidth: 0 }}>
          <div className="card">
            <div className="card-head"><div className="row"><Terminal size={20} /><h3>Журнал наживо</h3></div></div>
            <div className="console" ref={con}>
              {run.logs.map((l, i) => <div key={i} className={l.level}><span className="t">{l.t.toFixed(1).padStart(6, ' ')} с</span>{fin ? l.msg : hideMetrics(l.msg)}</div>)}
            </div>
          </div>
          {run.epochs.length > 0 && run.target && <EpochCharts run={run} />}
        </div>
      </div>
    </>
  )
}

// Поки модель не відпрацювала, значення метрик якості в журналі не показуються
// (усі дробові числа після першої назви метрики в рядку, втрати перед нею лишаються)
const METRIC_RE = /AUC-ROC|\bF1\b|Accuracy|Precision|Recall|R²|RMSE|MAE|Silhouette|точність/
const hideMetrics = (s: string) => {
  const m = METRIC_RE.exec(s)
  if (!m) return s
  return s.slice(0, m.index) + s.slice(m.index).replace(/-?\d+[.,]\d+/g, '…')
}

export function EpochCharts({ run }: { run: RunState }) {
  const metric = run.epochs[0]?.metric || ''
  const fin = run.status === 'done'
  return (
    <div className="card">
      <h3>Навчання HGT по епохах</h3>
      <p className="note" style={{ margin: '4px 0 12px' }}>{fin ? <>Функція втрат і {metricLabel[metric] || metric} на навчальній і валідаційній вибірках</> : <>Функція втрат на навчальній і валідаційній вибірках. Метрики якості з'являться, коли модель відпрацює.</>}</p>
      <div style={{ height: 220 }}>
        <ResponsiveContainer>
          <LineChart data={run.epochs} margin={{ left: 0, right: 10, top: 6 }}>
            <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
            <XAxis dataKey="epoch" /><YAxis width={52} tickFormatter={v => v.toFixed(2)} /><Tooltip formatter={(v: number) => fmt(v)} /><Legend />
            <Line type="monotone" dataKey="train_loss" name="Втрати, навчання" stroke="var(--c1)" dot={false} strokeWidth={2.5} isAnimationActive={false} />
            <Line type="monotone" dataKey="val_loss" name="Втрати, валідація" stroke="var(--c2)" dot={false} strokeWidth={2.5} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      {fin && <div style={{ height: 220, marginTop: 10 }}>
        <ResponsiveContainer>
          <LineChart data={run.epochs} margin={{ left: 0, right: 10, top: 6 }}>
            <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
            <XAxis dataKey="epoch" /><YAxis width={52} domain={['auto', 'auto']} tickFormatter={v => v.toFixed(2)} /><Tooltip formatter={(v: number) => fmt(v)} /><Legend />
            <Line type="monotone" dataKey="train_metric" name={`${metricLabel[metric] || metric}, навчання`} stroke="var(--c3)" dot={false} strokeWidth={2.5} isAnimationActive={false} />
            <Line type="monotone" dataKey="val_metric" name={`${metricLabel[metric] || metric}, валідація`} stroke="var(--c4)" dot={false} strokeWidth={2.5} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>}
    </div>
  )
}

function Mini({ rows, cols }: { rows: any[]; cols: [string, string][] }) {
  return (
    <div className="table-wrap" style={{ maxHeight: 320 }}>
      <table className="data"><thead><tr>{cols.map(c => <th key={c[0]}>{c[1]}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}>{cols.map(c => <td key={c[0]} className={typeof r[c[0]] === 'number' ? 'num' : ''}>{typeof r[c[0]] === 'number' ? fmt(r[c[0]]) : String(r[c[0]] ?? '—')}</td>)}</tr>)}</tbody>
      </table>
    </div>
  )
}

function StageDetail({ s, run, onOpen }: { s: Stage; run: RunState; onOpen: (p: Page) => void }) {
  const d = s.details || {}
  if (s.status === 'running' && !Object.keys(d).length) return <div className="note">Етап виконується, подробиці з'являться після завершення. Хід видно в журналі.</div>
  if (run.status !== 'done' && ['baseline', 'gnn', 'layers', 'evaluate', 'summary'].includes(s.id)) return <div className="note">Етап завершено. Метрики моделі з'являться, коли відпрацює весь конвеєр.</div>
  switch (s.id) {
    case 'read':
      return <div className="row"><span className="chip blue">{d.format}</span><span className="chip">{d.source}</span><span className="chip">рядків {fmt(d.rows)}</span><span className="chip">стовпців {d.cols}</span></div>
    case 'audit':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div className="row">{Object.entries(d.kinds || {}).map(([k, v]) => <span key={k} className="chip blue">{kindLabel[k] || k} {String(v)}</span>)}</div>
          <div className="row"><span className="chip">стовпців з пропусками {d.missing_cols}</span><span className="chip">пропусків {fmt(d.missing_pct, 2)}%</span><span className="chip orange">дублікатів {d.duplicates}</span></div>
        </div>
      )
    case 'clean':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="row"><span className="chip">рядків {fmt(d.rows_before)} → {fmt(d.rows_after)}</span><span className="chip green">ознак лишилось {d.kept}</span>
            {(d.entities || []).map((e: string) => <span key={e} className="chip blue">сутність {e}</span>)}</div>
          {d.dropped?.length > 0 && <Mini rows={d.dropped} cols={[['column', 'Стовпець'], ['reason', 'Причина вилучення']]} />}
          {d.imputed?.length > 0 && <Mini rows={d.imputed} cols={[['column', 'Стовпець'], ['method', 'Заповнення'], ['count', 'Кількість']]} />}
        </div>
      )
    case 'encode':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="row"><span className="chip">на вході {d.features_in}</span><span className="chip green">після кодування {d.features_out}</span><span className="chip">числових {d.numeric}</span><span className="chip">категорійних {d.categorical}</span></div>
          <Mini rows={(d.methods || []).slice(0, 40)} cols={[['column', 'Стовпець'], ['method', 'Перетворення'], ['out', 'Ознак']]} />
          {d.preview && <><b>Перші рядки матриці ознак після масштабування</b>
            <div className="table-wrap" style={{ maxHeight: 220 }}><table className="data"><thead><tr>{d.preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>{d.preview.rows.map((r: number[], i: number) => <tr key={i}>{r.map((v, j) => <td key={j} className="num" style={{ color: v > 0 ? 'var(--c1)' : v < 0 ? 'var(--c2)' : undefined }}>{v.toFixed(3)}</td>)}</tr>)}</tbody></table></div></>}
        </div>
      )
    case 'ees':
      if (d.available === false) return <div className="alert">{d.reason}</div>
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="formula">EES = base<sup>0.8</sup> × endorsement × synergy × time_decay × threshold_bonus, EES ≤ 5</div>
          <Mini rows={(d.mapping || []).filter((m: any) => m.column)} cols={[['label', 'Роль у формулі'], ['column', 'Стовпець']]} />
          {d.stats && <div className="row"><span className="chip green">EES середнє {fmt(d.stats.ees.mean, 3)}</span><span className="chip">мінімум {fmt(d.stats.ees.min, 3)}</span><span className="chip">максимум {fmt(d.stats.ees.max, 3)}</span>
            {d.existing_corr != null && <span className="chip blue">кореляція з наявним EES {fmt(d.existing_corr, 3)}</span>}</div>}
        </div>
      )
    case 'split':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', height: 34, borderRadius: 10, overflow: 'hidden', fontWeight: 700, color: '#fff', fontSize: '.92rem' }}>
            <div style={{ flex: d.train, background: 'var(--c1)', display: 'grid', placeItems: 'center' }}>навчання {fmt(d.train)}</div>
            <div style={{ flex: d.val, background: 'var(--c4)', display: 'grid', placeItems: 'center' }}>валідація {fmt(d.val)}</div>
            <div style={{ flex: d.test, background: 'var(--c2)', display: 'grid', placeItems: 'center' }}>тест {fmt(d.test)}</div>
          </div>
          {d.class_counts && <div className="row">{d.class_counts.map((c: any) => <span key={c.class} className="chip">клас «{c.class}» {fmt(c.count)}</span>)}</div>}
        </div>
      )
    case 'graph':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="row"><span className="chip blue">вузлів {fmt(d.total_nodes)}</span><span className="chip blue">ребер {fmt(d.total_edges)}</span><span className="chip">типів вузлів {d.node_types?.length}</span><span className="chip">типів ребер {d.edge_types?.length}</span><span className="chip">сусідів k = {d.knn}</span></div>
          <Mini rows={d.node_types || []} cols={[['type', 'Тип вузлів'], ['source', 'Джерело'], ['count', 'Вузлів'], ['features', 'Ознак'], ['avg_in_degree', 'Вхідний ступінь']]} />
          <button className="btn" onClick={() => onOpen('graph')}>Відкрити схему графу <ArrowRight size={18} /></button>
        </div>
      )
    case 'baseline':
      return <Mini rows={d.models || []} cols={[['name', 'Модель'], ...Object.keys(d.models?.[0] || {}).filter(k => k !== 'name').map(k => [k, metricLabel[k] || k] as [string, string])]} />
    case 'gnn':
      return (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="row"><span className="chip blue">шарів {d.layers ?? 3}</span>{d.params && <span className="chip">параметрів {fmt(d.params)}</span>}{d.best_epoch && <span className="chip green">найкраща епоха {d.best_epoch}</span>}<span className="chip">епох {run.epoch_total}</span></div>
          {d.test && <div className="row">{Object.entries(d.test).map(([k, v]) => <span key={k} className="chip">{metricLabel[k] || k} {fmt(v as number)}</span>)}</div>}
          <button className="btn" onClick={() => onOpen('layers')}>Що відбувається на кожному шарі <ArrowRight size={18} /></button>
        </div>
      )
    case 'layers':
      return <button className="btn" onClick={() => onOpen('layers')}>Відкрити аналіз трьох шарів <ArrowRight size={18} /></button>
    case 'evaluate':
      return <div className="row"><span className="chip green">найкраща {d.best}</span><span className="chip">за {metricLabel[d.metric] || d.metric}</span></div>
    case 'reduce':
      return <div className="row"><span className="chip">компонент {d.components}</span><span className="chip green">дві компоненти пояснюють {fmt((d.explained_2d || 0) * 100, 1)}%</span></div>
    case 'cluster':
      return <div className="row"><span className="chip green">кластерів {d.best_k}</span><span className="chip">силует {fmt(d.silhouette)}</span>{(d.sizes || []).map((s: number, i: number) => <span key={i} className="chip">кластер {i} · {fmt(s)}</span>)}</div>
    case 'summary':
      return <div className="alert ok">{d.text}</div>
    default:
      return <pre className="text">{JSON.stringify(d, null, 2)}</pre>
  }
}
