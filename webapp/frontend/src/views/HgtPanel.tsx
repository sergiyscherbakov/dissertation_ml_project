/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useRef, useState } from 'react'
import { Network, Loader2, AlertTriangle } from 'lucide-react'
import { fmt, HEX } from '../api'
import { encodePair, type HgtMeta, type HgtResult } from '../hgt'

// Графова модель HGT для сторінки «Оцінка кандидата»: завантаження у Web Worker, розрахунок для всіх вакансій,
// пояснення для вибраної вакансії (увага за типами зв'язків на кожному шарі, найближчі пари графу).

type Meta = Omit<HgtMeta, 'layers' | 'proj' | 'head' | 'knn_index' | 'bin'>
export interface PairIn { vi: number; x: Float64Array; role: string; source: string; vid: string }
export interface HgtInput { names: string[]; role: string; ees: number; pairs: PairIn[] }

// джерело резюме для анкети невідоме — береться найчастіше серед пар графу
function modeSource(meta: Meta): string {
  const links = meta.record_links.v_candidate_source, names = meta.entities.v_candidate_source
  if (!links || !names) return ''
  const cnt = new Array(names.length).fill(0)
  for (const i of links) cnt[i]++
  return names[cnt.indexOf(Math.max(...cnt))]
}

function pairRaw(names: string[], o: PairIn, role: string, src: string): Record<string, any> {
  const raw: Record<string, any> = {}
  names.forEach((n, i) => { if (!n.startsWith('candidate_role_') && !n.startsWith('vacancy_role_')) raw[n] = o.x[i] })
  raw.candidate_role = role; raw.vacancy_role = o.role; raw.vacancy_source = o.source; raw.vacancy_id = o.vid
  raw.candidate_source = src
  return raw
}

function nodesFor(meta: Meta, raw: Record<string, any>): number[] {
  return meta.node_types.filter(t => t !== 'record').map(nt => {
    if (nt === 'e_candidate_id') return -1   // кандидат з анкети — новий вузол графу
    const col = nt.slice(2), names = meta.entities[nt]
    const i = names.indexOf(String(raw[col]))
    return i
  })
}

export function useHgt(input: HgtInput | null) {
  const w = useRef<Worker | null>(null)
  const [meta, setMeta] = useState<Meta | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [p, setP] = useState<{ id: number; p: Float32Array } | null>(null)
  const [prog, setProg] = useState<number | null>(null)
  const [one, setOne] = useState<{ vi: number; r: HgtResult } | null>(null)
  const seq = useRef(0)
  const pending = useRef<Map<number, number>>(new Map())
  const order = useRef<number[]>([])

  useEffect(() => {
    const wk = new Worker(new URL('../hgtWorker.ts', import.meta.url), { type: 'module' })
    w.current = wk
    wk.onmessage = (ev: MessageEvent<any>) => {
      const d = ev.data
      if (d.type === 'ready') setMeta(d.meta)
      else if (d.type === 'error') setErr(d.message)
      else if (d.type === 'progress' && d.id === seq.current) setProg(d.done / d.total)
      else if (d.type === 'done' && d.id === seq.current) { setP({ id: d.id, p: d.p }); setProg(null) }
      else if (d.type === 'one') { const vi = pending.current.get(d.id); if (vi !== undefined) setOne({ vi, r: d.result }) }
    }
    wk.onerror = e => setErr(e.message || 'Помилка графової моделі')
    wk.postMessage({ type: 'load', base: location.href })
    return () => wk.terminate()
  }, [])

  const prepared = useMemo(() => {
    if (!meta || !input) return null
    const dim = meta.encode.names.length, n = input.pairs.length, k = meta.node_types.length - 1
    const x = new Float32Array(n * dim), nodes = new Int32Array(n * k), src = modeSource(meta)
    input.pairs.forEach((o, i) => {
      const raw = pairRaw(input.names, o, input.role, src)
      x.set(encodePair(meta as HgtMeta, raw, input.ees), i * dim)
      nodes.set(nodesFor(meta, raw), i * k)
    })
    return { dim, k, x, nodes, vis: input.pairs.map(o => o.vi) }
  }, [meta, input])

  useEffect(() => {
    if (!prepared || !w.current) return
    const id = ++seq.current
    order.current = prepared.vis
    setP(null); setProg(0)
    w.current.postMessage({ type: 'score', id, dim: prepared.dim, x: prepared.x.slice(), nodes: prepared.nodes })
  }, [prepared])

  const byVi = useMemo(() => {
    if (!p) return null
    const m = new Map<number, number>()
    order.current.forEach((vi, i) => m.set(vi, p.p[i]))
    return m
  }, [p])

  const explain = (vi: number) => {
    if (!prepared || !w.current) return
    const i = prepared.vis.indexOf(vi)
    if (i < 0) return
    const id = ++seq.current + 1e6
    pending.current.set(id, vi)
    w.current.postMessage({ type: 'one', id, x: prepared.x.slice(i * prepared.dim, (i + 1) * prepared.dim), nodes: prepared.nodes.slice(i * prepared.k, (i + 1) * prepared.k) })
  }
  return { meta, err, byVi, prog, one, explain }
}

const EDGE_UA: Record<string, string> = {
  e_candidate_id: 'кандидат', e_vacancy_id: 'вакансія', v_candidate_source: 'джерело резюме', v_vacancy_source: 'джерело вакансії',
  v_candidate_role: 'група кандидата', record: 'схожі пари (similar)',
}

export function HgtExplain({ meta, one, title, vacTitle, roleLabel }: {
  meta: Meta; one: { vi: number; r: HgtResult } | null; title: string; vacTitle: (vid: string) => string; roleLabel: (k: string) => string
}) {
  if (!one) return <div className="card mt"><div className="empty"><Loader2 className="spin" /> Графова модель рахує пояснення</div></div>
  const r = one.r
  const kinds = meta.node_types.filter(t => t !== 'record').concat('record')
  const share = r.att.map(layer => Object.fromEntries(kinds.map(k => [k, layer.filter(a => a.node === k).reduce((s, a) => s + a.w, 0)])))
  const last = r.att[r.att.length - 1].filter(a => a.rec !== undefined)
  const link = (nt: string, rec: number) => { const i = meta.record_links[nt]?.[rec]; return i === undefined ? '' : meta.entities[nt][i] }
  return (
    <div className="card mt">
      <div className="card-head"><div className="row"><Network color="var(--c4)" /><h2>Як порахувала графова модель HGT: {title}</h2></div>
        <span className={`chip ${r.p >= 0.5 ? 'green' : ''}`}>{fmt(r.p * 100, 1)}%</span></div>
      <p className="note" style={{ margin: '4px 0 14px' }}>Пара кандидат — вакансія стала новим вузлом-записом графу. Він отримав ребра від вузла кандидата (новий вузол, його стан
        модель будує з цієї пари), вузла вакансії, вузлів джерел і професійної групи та від {meta.knn} найсхожіших пар навчального графу. На кожному з трьох шарів
        запис збирає повідомлення від сусідів з вагами уваги, після третього шару голова моделі дає ймовірність. Логарифм шансів {fmt(r.logit, 3)}.</p>
      <h3 style={{ margin: '6px 0 10px' }}>Частка уваги за типами зв'язків</h3>
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        {share.map((s, li) => (
          <div key={li} style={{ display: 'grid', gridTemplateColumns: '70px minmax(0, 1fr)', gap: 10, alignItems: 'center' }}>
            <b>Шар {li + 1}</b>
            <div style={{ display: 'flex', height: 22, borderRadius: 6, overflow: 'hidden' }}>
              {kinds.map((k, i) => s[k] > 0.005 && <i key={k} title={`${EDGE_UA[k] || k}: ${fmt(s[k] * 100, 1)}%`} style={{ width: `${s[k] * 100}%`, background: HEX[i % HEX.length] }} />)}
            </div>
          </div>
        ))}
      </div>
      <div className="row" style={{ gap: 14, marginTop: 10, flexWrap: 'wrap' }}>
        {kinds.map((k, i) => <span key={k} className="row note" style={{ gap: 6 }}><i style={{ width: 12, height: 12, borderRadius: 3, background: HEX[i % HEX.length], display: 'inline-block' }} />
          {EDGE_UA[k] || k} {fmt(share[share.length - 1][k] * 100, 1)}%</span>)}
      </div>
      <p className="note" style={{ marginTop: 6 }}>Відсотки біля назв — третій шар. Наведіть на смугу, щоб побачити частку на іншому шарі.</p>
      <h3 style={{ margin: '18px 0 8px' }}>Найсхожіші пари навчального графу</h3>
      <div className="table-wrap"><table className="data"><thead><tr><th>Вакансія пари</th><th>Група кандидата пари</th><th>Мітка</th><th>Відстань</th><th>Увага, шар 3</th></tr></thead>
        <tbody>{last.map(a => {
          const i = r.neighbors.idx.indexOf(a.rec!)
          return <tr key={a.rec}>
            <td style={{ whiteSpace: 'normal', minWidth: 200 }}>{vacTitle(link('e_vacancy_id', a.rec!))}</td>
            <td style={{ whiteSpace: 'normal' }}>{roleLabel(link('v_candidate_role', a.rec!))}</td>
            <td>{meta.record_labels.y[a.rec!] ? <span className="chip green">підходить</span> : <span className="chip">не підходить</span>}</td>
            <td className="num">{fmt(r.neighbors.dist[i], 2)}</td><td className="num">{fmt(a.w * 100, 1)}%</td></tr>
        })}</tbody></table></div>
      <p className="note" style={{ marginTop: 8 }}>Сусіди знайдені в просторі ознак записів ({meta.encode.names.length} ознак після кодування). Мітка — чи пара в датасеті вважалась відповідною.</p>
    </div>
  )
}

export function HgtStatus({ meta, err, prog }: { meta: Meta | null; err: string | null; prog: number | null }) {
  if (err) return <div className="alert err" style={{ marginBottom: 20 }}><AlertTriangle />Графова модель: {err}</div>
  if (!meta) return <div className="note" style={{ marginBottom: 12 }}><Loader2 className="spin" size={16} /> Завантаження графової моделі HGT</div>
  if (prog !== null) return <div style={{ marginBottom: 12 }}><div className="note">HGT рахує вакансії: {Math.round(prog * 100)}%</div><div className="progress" style={{ marginTop: 6 }}><i style={{ width: `${Math.max(3, prog * 100)}%` }} /></div></div>
  return null
}
