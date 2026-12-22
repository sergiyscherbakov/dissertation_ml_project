/* eslint-disable @typescript-eslint/no-explicit-any */
import { useMemo, useState } from 'react'
import { Info } from 'lucide-react'
import { fmt, type RunState } from '../api'
import { edgeColor, edgeLabel, typeColor, typeLabel } from '../components/graphUtil'

export default function GraphView({ run }: { run: RunState }) {
  const g = run.result?.graph
  const layersRes = run.result?.layers
  const live = run.result?.live_layers
  const nL = layersRes?.n_layers || live?.share?.length || 3
  const [layer, setLayer] = useState(nL - 1)
  const [ex, setEx] = useState(0)
  if (!g) return <div className="empty">Граф ще не побудовано</div>

  // частка уваги, яку записи отримують через кожен тип ребер
  const shares: Record<string, number> | undefined = layersRes
    ? Object.fromEntries((layersRes.layers[layer + 1]?.attention || []).filter((a: any) => a.dst === 'record').map((a: any) => [a.edge, a.share]))
    : live?.share?.[layer]
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Граф і зв'язки</h1>
          <p>Таблиця перетворена на гетерогенний граф. Кожен рядок стає вузлом «Запис», ключі сутностей і категорійні значення стають окремими
            типами вузлів, а схожі записи з'єднуються ребрами. Товщина ребра показує, яку частку уваги записи отримують через цей зв'язок на обраному шарі.</p>
        </div>
        <div className="seg">{Array.from({ length: nL }, (_, i) => <button key={i} className={layer === i ? 'active' : ''} onClick={() => setLayer(i)}>Шар {i + 1}</button>)}</div>
      </div>
      <div className="grid g4" style={{ marginBottom: 20 }}>
        <div className="stat"><div className="label">Вузлів</div><div className="value">{fmt(g.total_nodes)}</div></div>
        <div className="stat"><div className="label">Ребер</div><div className="value">{fmt(g.total_edges)}</div></div>
        <div className="stat"><div className="label">Типів вузлів</div><div className="value">{g.node_types.length}</div></div>
        <div className="stat"><div className="label">Типів ребер</div><div className="value">{g.edge_types.length}</div><div className="sub">сусідів k = {g.knn}</div></div>
      </div>
      <div className="grid g2 wide1">
        <div className="card">
          <h2>Схема графу</h2>
          <p className="note" style={{ margin: '4px 0 10px' }}>Типи вузлів і зв'язки між ними. Підпис ребра показує частку уваги на шарі {layer + 1}.</p>
          <Schema g={g} shares={shares} />
        </div>
        <div className="card">
          <h2>Типи ребер</h2>
          <p className="note" style={{ margin: '4px 0 14px' }}>Кількість ребер і частка уваги, яку отримують записи на шарі {layer + 1}</p>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {g.edge_types.map((e: any) => {
              const sh = shares?.[e.key]
              return (
                <div key={e.key}>
                  <div className="row" style={{ fontSize: '1rem' }}>
                    <i style={{ width: 14, height: 14, borderRadius: 4, background: edgeColor(e.key, g.node_types) }} />
                    <b style={{ flex: 1 }}>{edgeLabel(e.key, g.node_types)}</b>
                    <span className="note">{fmt(e.count)} ребер</span>
                    {sh !== undefined && <span className="chip blue">{fmt(sh * 100, 1)}% уваги</span>}
                  </div>
                  {sh !== undefined && <div className="bar" style={{ marginTop: 6 }}><i style={{ width: `${Math.min(100, sh * 100)}%`, background: edgeColor(e.key, g.node_types) }} /></div>}
                </div>
              )
            })}
          </div>
        </div>
      </div>
      <div className="card mt">
        <div className="card-head">
          <div><h2>Підграф навколо запису</h2>
            <p>Усі ребра, що входять у тестовий запис, з вагою уваги на шарі {layer + 1}. Ваги всіх вхідних ребер запису в сумі дають 1.</p></div>
          {layersRes?.examples && <div className="seg">{layersRes.examples.map((e: any, i: number) => <button key={i} className={ex === i ? 'active' : ''} onClick={() => setEx(i)}>Запис {e.record}</button>)}</div>}
        </div>
        {!layersRes ? <div className="alert info"><Info />Підграф з вагами з'явиться після навчання моделі</div> :
          <Ego e={layersRes.examples[ex]} layer={layer} nodeTypes={g.node_types} nL={nL} />}
      </div>
    </>
  )
}

function Schema({ g, shares }: { g: any; shares?: Record<string, number> }) {
  const W = 640, H = 520, cx = W / 2, cy = H / 2
  const others = g.node_types.filter((n: any) => n.type !== 'record')
  const R = 190
  const pos: Record<string, { x: number; y: number }> = { record: { x: cx, y: cy } }
  others.forEach((n: any, i: number) => {
    const a = (2 * Math.PI * i) / Math.max(others.length, 1) - Math.PI / 2
    pos[n.type] = { x: cx + R * Math.cos(a), y: cy + R * Math.sin(a) }
  })
  const maxShare = Math.max(0.0001, ...Object.values(shares || {}))
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxHeight: 540 }}>
      {others.map((n: any) => {
        const p = pos[n.type]
        const key = `${n.type}__rev_has__record`
        const sh = shares?.[key]
        const w = sh !== undefined ? 2 + 14 * (sh / maxShare) : 3
        const mx = (p.x + cx) / 2, my = (p.y + cy) / 2
        return (
          <g key={n.type}>
            <line x1={cx} y1={cy} x2={p.x} y2={p.y} stroke={typeColor(n.type, g.node_types)} strokeOpacity={.55} strokeWidth={w} strokeLinecap="round" />
            {sh !== undefined && <g><rect x={mx - 30} y={my - 13} width={60} height={24} rx={8} fill="var(--surface)" stroke="var(--border)" />
              <text x={mx} y={my + 4} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--text)">{(sh * 100).toFixed(1)}%</text></g>}
          </g>
        )
      })}
      {(() => {
        const sh = shares?.['record__similar__record']
        const w = sh !== undefined ? 2 + 14 * (sh / maxShare) : 3
        return <g>
          <path d={`M ${cx - 30} ${cy - 40} C ${cx - 90} ${cy - 150}, ${cx + 90} ${cy - 150}, ${cx + 30} ${cy - 40}`} fill="none" stroke="var(--c1)" strokeOpacity={.55} strokeWidth={w} />
          <text x={cx} y={cy - 128} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--c1)">схожий{sh !== undefined ? ` · ${(sh * 100).toFixed(1)}%` : ''}</text>
        </g>
      })()}
      {others.map((n: any) => {
        const p = pos[n.type]
        const lab = typeLabel(n.type, g.node_types)
        return (
          <g key={n.type}>
            <circle cx={p.x} cy={p.y} r={34} fill={typeColor(n.type, g.node_types)} />
            <text x={p.x} y={p.y + 5} textAnchor="middle" fontSize={14} fontWeight={800} fill="#fff">{fmt(n.count)}</text>
            <text x={p.x} y={p.y + 54} textAnchor="middle" fontSize={14} fontWeight={700} fill="var(--text)">{lab.length > 24 ? lab.slice(0, 23) + '…' : lab}</text>
            <text x={p.x} y={p.y + 72} textAnchor="middle" fontSize={12} fill="var(--muted)">{n.group === 'entity' ? 'сутність' : 'значення'}</text>
          </g>
        )
      })}
      <circle cx={cx} cy={cy} r={48} fill="var(--c1)" />
      <text x={cx} y={cy - 2} textAnchor="middle" fontSize={16} fontWeight={800} fill="#fff">Запис</text>
      <text x={cx} y={cy + 18} textAnchor="middle" fontSize={13} fill="#fff">{fmt(g.node_types[0].count)}</text>
    </svg>
  )
}

function Ego({ e, layer, nodeTypes, nL }: { e: any; layer: number; nodeTypes: any[]; nL: number }) {
  const edges = useMemo(() => [...e.edges].sort((a: any, b: any) => b.w[layer] - a.w[layer]), [e, layer])
  const W = 720, H = 560, cx = W / 2, cy = H / 2
  const n = edges.length
  const maxW = Math.max(...edges.map((x: any) => x.w[layer]), 1e-6)
  return (
    <div className="grid pipe">
      <div>
        <svg viewBox={`0 0 ${W} ${H}`} width="100%">
          {edges.map((ed: any, i: number) => {
            const a = (2 * Math.PI * i) / n - Math.PI / 2
            const r = 215
            const x = cx + r * Math.cos(a), y = cy + r * Math.sin(a)
            const w = ed.w[layer]
            const col = edgeColor(ed.edge, nodeTypes)
            const node = e.nodes.find((nn: any) => nn.id === ed.source)
            const lab = node?.label || ed.source
            const anchor = Math.cos(a) > 0.2 ? 'start' : Math.cos(a) < -0.2 ? 'end' : 'middle'
            return (
              <g key={i}>
                <line x1={x} y1={y} x2={cx} y2={cy} stroke={col} strokeWidth={1.5 + 12 * (w / maxW)} strokeOpacity={.25 + .65 * (w / maxW)} strokeLinecap="round">
                  <title>{`${lab} → запис ${e.record}, вага ${w.toFixed(4)}`}</title>
                </line>
                <circle cx={x} cy={y} r={16} fill={col} />
                <text x={x + Math.cos(a) * 24} y={y + Math.sin(a) * 24 + 5} textAnchor={anchor} fontSize={13} fill="var(--text)" fontWeight={600}>{lab.length > 26 ? lab.slice(0, 25) + '…' : lab}</text>
                <text x={(x + cx) / 2} y={(y + cy) / 2} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--text-2)" style={{ paintOrder: 'stroke', stroke: 'var(--surface)', strokeWidth: 4 }}>{w.toFixed(3)}</text>
              </g>
            )
          })}
          <circle cx={cx} cy={cy} r={44} fill="var(--c1)" stroke="var(--surface)" strokeWidth={4} />
          <text x={cx} y={cy - 2} textAnchor="middle" fontSize={15} fontWeight={800} fill="#fff">Запис</text>
          <text x={cx} y={cy + 17} textAnchor="middle" fontSize={14} fill="#fff">{e.record}</text>
        </svg>
        <div className="row" style={{ justifyContent: 'center', gap: 10 }}>
          <span className="chip">факт {String(e.true)}</span><span className="chip blue">прогноз {String(e.pred)}</span>
          {e.proba !== undefined && <span className="chip green">впевненість {fmt(e.proba, 3)}</span>}
        </div>
      </div>
      <div style={{ minWidth: 0 }}>
        <h3 style={{ marginBottom: 10 }}>Вхідні ребра і ваги уваги на кожному шарі</h3>
        <div className="table-wrap" style={{ maxHeight: 470 }}>
          <table className="data">
            <thead><tr><th>Звідки</th><th>Зв'язок</th>{Array.from({ length: nL }, (_, i) => <th key={i} style={{ color: i === layer ? 'var(--primary)' : undefined }}>Шар {i + 1}</th>)}</tr></thead>
            <tbody>{edges.map((ed: any, i: number) => {
              const node = e.nodes.find((nn: any) => nn.id === ed.source)
              return (<tr key={i}><td title={node?.label}>{node?.label}</td><td>{ed.rel === 'similar' ? 'схожий запис' : 'значення або сутність'}</td>
                {ed.w.map((w: number, j: number) => <td key={j} className="num" style={{ fontWeight: j === layer ? 800 : 400 }}>{w.toFixed(4)}</td>)}</tr>)
            })}</tbody>
          </table>
        </div>
        <h3 style={{ margin: '18px 0 10px' }}>Ознаки запису з найбільшим відхиленням</h3>
        <div className="row">{e.features.map((f: any) => <span key={f.feature} className={`chip ${f.value > 0 ? 'blue' : 'orange'}`}>{f.feature} {f.value > 0 ? '+' : ''}{f.value}</span>)}</div>
      </div>
    </div>
  )
}
