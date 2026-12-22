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
      {layersRes && <Architecture g={g} L={layersRes} gnn={run.result?.gnn} />}
      <div className="grid g2 wide1 mt">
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

// Повна архітектура тришарової моделі, розгорнута по шарах: кожен тип вузлів має свій стан на кожному шарі,
// між шарами повідомлення йдуть по кожному типу ребер (товщина — частка уваги на цьому шарі), пунктир — з'єднання пропуску з воротами
function Architecture({ g, L, gnn }: { g: any; L: any; gnn: any }) {
  const types: any[] = g.node_types
  const nL: number = L.n_layers || 3
  const hidden = gnn?.hidden ?? L.layers?.[1]?.dim ?? 32
  const heads = gnn?.heads ?? 4
  const colX = [70, 250, 420, 590, 760, 930]          // ознаки, проєкція, шар 1, шар 2, шар 3, вихід
  const rowH = 74, top = 96
  const H = top + types.length * rowH + 30, W = 1060
  const y = (i: number) => top + i * rowH + rowH / 2
  const ti = Object.fromEntries(types.map((t, i) => [t.type, i]))
  const rec = ti['record'] ?? 0
  const att = (layer: number) => Object.fromEntries(((L.layers?.[layer]?.attention) || []).map((a: any) => [a.edge, a]))
  const prior = (layer: number) => Object.fromEntries(((L.layers?.[layer]?.prior) || []).map((a: any) => [a.edge, a.value]))
  const skip = (layer: number) => Object.fromEntries(((L.layers?.[layer]?.skip) || []).map((a: any) => [a.node, a.value]))
  const short = (t: any) => { const s = typeLabel(t.type, types); return s.length > 22 ? s.slice(0, 21) + '…' : s }
  const heads3 = ['Вхідні ознаки', 'Вхідна проєкція', ...Array.from({ length: nL }, (_, i) => `Шар HGT ${i + 1}`), 'Вихід']
  return (
    <div className="card">
      <h2>Архітектура тришарової моделі HGT</h2>
      <p className="note" style={{ margin: '4px 0 10px' }}>Граф розгорнуто по шарах. Кожен тип вузлів має власний стан на кожному шарі. На шарі HGT вузол збирає
        повідомлення від сусідів через кожен тип ребер з окремими матрицями ключів, запитів і значень, {heads} голови уваги і апріорною вагою зв'язку p<sub>rel</sub>;
        увага нормується по всіх вхідних ребрах вузла. Товщина лінії — частка уваги, яку отримує вузол через цей тип ребер на цьому шарі. Пунктир — з'єднання
        пропуску: ворота α змішують новий стан з попереднім. Наведіть на лінію, щоб побачити значення.</p>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ display: 'block' }}>
        {heads3.map((h, i) => <text key={h} x={i < colX.length ? colX[i] : 0} y={30} textAnchor="middle" fontSize={14} fontWeight={800} fill="var(--text)">{h}</text>)}
        <text x={colX[0]} y={50} textAnchor="middle" fontSize={12} fill="var(--muted)">ознак у типу</text>
        <text x={colX[1]} y={50} textAnchor="middle" fontSize={12} fill="var(--muted)">лінійний шар → {hidden}</text>
        {Array.from({ length: nL }, (_, i) => <text key={i} x={colX[2 + i]} y={50} textAnchor="middle" fontSize={12} fill="var(--muted)">{hidden} × {heads} голови</text>)}
        <text x={colX[5]} y={50} textAnchor="middle" fontSize={12} fill="var(--muted)">класифікатор записів</text>
        {Array.from({ length: nL }, (_, i) => <rect key={i} x={colX[2 + i] - 62} y={62} width={124} height={H - 72} rx={14} fill="var(--c1)" fillOpacity={0.05} stroke="var(--border)" />)}

        {/* ознаки → проєкція */}
        {types.map((t, i) => <line key={'p' + t.type} x1={colX[0] + 44} y1={y(i)} x2={colX[1] - 22} y2={y(i)} stroke={typeColor(t.type, types)} strokeWidth={2} strokeOpacity={0.6} />)}
        {/* повідомлення між шарами: від стану типу src на шарі l до стану типу dst на шарі l+1 */}
        {Array.from({ length: nL }, (_, l) => {
          const A = att(l + 1), Pr = prior(l + 1), S = skip(l + 1)
          const x1 = colX[1 + l] + 18, x2 = colX[2 + l] - 18
          return <g key={'l' + l}>
            {g.edge_types.map((e: any) => {
              const a = A[e.key]; const s = a?.share ?? 0
              // у сутностей і значень один вхідний тип ребер (частка завжди 100%), тож товщину за увагою показуємо лише для входу в «Запис»
              const toRec = e.dst === 'record'
              const w = toRec ? 1.5 + 22 * s : 1.6
              const op = toRec ? 0.45 + 0.5 * Math.min(1, s * 2) : 0.3
              const ys = y(ti[e.src]), yd = y(ti[e.dst])
              const self = e.src === e.dst
              const d = self ? `M ${x1} ${ys - 6} C ${(x1 + x2) / 2} ${ys - 46}, ${(x1 + x2) / 2} ${ys - 46}, ${x2} ${yd - 6}`
                : `M ${x1} ${ys} C ${(x1 + x2) / 2} ${ys}, ${(x1 + x2) / 2} ${yd}, ${x2} ${yd}`
              return <path key={e.key} d={d} fill="none" stroke={self ? 'var(--c1)' : typeColor(e.src, types)} strokeWidth={w} strokeOpacity={op} strokeDasharray={toRec ? undefined : '1 0'}>
                <title>{`Шар ${l + 1}: ${typeLabel(e.src, types)} → ${typeLabel(e.dst, types)} (${e.rel})\nчастка уваги ${(s * 100).toFixed(1)}%, середня вага ребра ${a ? a.mean.toFixed(4) : '—'}\np_rel ${Pr[e.key] !== undefined ? Pr[e.key].toFixed(3) : '—'}, ребер ${e.count.toLocaleString('uk-UA')}`}</title>
              </path>
            })}
            {types.map((t, i) => <g key={'s' + t.type}>
              <line x1={x1} y1={y(i) + 14} x2={x2} y2={y(i) + 14} stroke="var(--muted)" strokeDasharray="4 4" strokeWidth={1.5} strokeOpacity={0.7}>
                <title>{`Пропуск ${typeLabel(t.type, types)}, шар ${l + 1}: α = ${S[t.type] !== undefined ? S[t.type].toFixed(3) : '—'}`}</title></line>
            </g>)}
          </g>
        })}
        {/* вузли станів */}
        {types.map((t, i) => <g key={'n' + t.type}>
          <rect x={colX[0] - 62} y={y(i) - 20} width={124} height={40} rx={10} fill="var(--surface)" stroke={typeColor(t.type, types)} strokeWidth={2} />
          <text x={colX[0]} y={y(i) - 3} textAnchor="middle" fontSize={12} fontWeight={700} fill="var(--text)">{short(t)}</text>
          <text x={colX[0]} y={y(i) + 13} textAnchor="middle" fontSize={11} fill="var(--muted)">{fmt(t.count)} вузл. · {t.features} озн.</text>
          {Array.from({ length: nL + 1 }, (_, k) => <circle key={k} cx={colX[1 + k]} cy={y(i)} r={17} fill={typeColor(t.type, types)}>
            <title>{`${typeLabel(t.type, types)}: ${k === 0 ? 'після вхідної проєкції' : `після шару ${k}`}, розмір ${hidden}`}</title></circle>)}
        </g>)}
        {/* вихід: лише вузли «Запис» */}
        <line x1={colX[4] + 18} y1={y(rec)} x2={colX[5] - 58} y2={y(rec)} stroke="var(--c1)" strokeWidth={3} />
        <rect x={colX[5] - 58} y={y(rec) - 24} width={116} height={48} rx={10} fill="var(--c1)" />
        <text x={colX[5]} y={y(rec) - 3} textAnchor="middle" fontSize={13} fontWeight={800} fill="#fff">Лінійний шар</text>
        <text x={colX[5]} y={y(rec) + 14} textAnchor="middle" fontSize={12} fill="#fff">сигмоїда → p</text>
        <line x1={colX[5] + 58} y1={y(rec)} x2={W - 14} y2={y(rec)} stroke="var(--c1)" strokeWidth={3} markerEnd="url(#arr)" />
        <defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--c1)" /></marker></defs>
      </svg>
      <div className="row" style={{ gap: 18, margin: '6px 0 4px', fontSize: '.92rem' }}>
        <span className="row" style={{ gap: 6 }}><i style={{ width: 28, height: 6, borderRadius: 3, background: 'var(--c1)' }} /> вхід у «Запис», товщина — частка уваги</span>
        <span className="row" style={{ gap: 6 }}><i style={{ width: 28, height: 2, background: 'var(--muted)', opacity: .6 }} /> «Запис» → сутність чи значення</span>
        <span className="row" style={{ gap: 6 }}><i style={{ width: 28, borderTop: '2px dashed var(--muted)' }} /> пропуск із воротами α</span>
      </div>
      <div className="table-wrap mt"><table className="data"><thead><tr><th>Тип вузлів</th>{Array.from({ length: nL }, (_, l) => <th key={l}>α шар {l + 1}</th>)}</tr></thead>
        <tbody>{types.map(t => <tr key={t.type}><td>{typeLabel(t.type, types)}</td>{Array.from({ length: nL }, (_, l) => { const v = skip(l + 1)[t.type]; return <td key={l} className="num">{v === undefined ? '—' : fmt(v, 3)}</td> })}</tr>)}</tbody></table></div>
      <p className="note" style={{ marginTop: 6 }}>α — частка нового стану після шару: стан = α · повідомлення шару + (1 − α) · попередній стан.</p>
      <div className="grid g3 mt">
        {Array.from({ length: nL }, (_, l) => {
          const A = (L.layers?.[l + 1]?.attention || []).filter((a: any) => a.dst === 'record').sort((a: any, b: any) => b.share - a.share)
          return <div key={l}><h3 style={{ marginBottom: 8 }}>Шар {l + 1}: увага записів</h3>
            {A.map((a: any) => {
              const [src] = a.edge.split('__')
              return <div key={a.edge} style={{ marginBottom: 6 }}>
                <div className="row" style={{ justifyContent: 'space-between', fontSize: '.92rem' }}><span>{src === 'record' ? 'схожі записи' : typeLabel(src, types)}</span><b>{(a.share * 100).toFixed(1)}%</b></div>
                <div className="bar"><i style={{ width: `${a.share * 100}%`, background: src === 'record' ? 'var(--c1)' : typeColor(src, types) }} /></div>
              </div>
            })}
          </div>
        })}
      </div>
    </div>
  )
}

function Schema({ g, shares }: { g: any; shares?: Record<string, number> }) {
  const W = 760, H = 620, cx = W / 2, cy = H / 2
  const others = g.node_types.filter((n: any) => n.type !== 'record')
  const R = 190
  const pos: Record<string, { x: number; y: number; dx: number; dy: number }> = { record: { x: cx, y: cy, dx: 0, dy: 0 } }
  const step = (2 * Math.PI) / Math.max(others.length, 1)
  others.forEach((n: any, i: number) => {
    // зсув на півкроку, щоб жоден вузол не стояв точно над чи під центром
    const a = step * i - Math.PI / 2 + step / 2
    pos[n.type] = { x: cx + R * Math.cos(a), y: cy + R * Math.sin(a), dx: Math.cos(a), dy: Math.sin(a) }
  })
  const maxShare = Math.max(0.0001, ...Object.values(shares || {}))
  return (
    <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxHeight: 620 }}>
      {others.map((n: any) => {
        const p = pos[n.type]
        const key = `${n.type}__rev_has__record`
        const sh = shares?.[key]
        const w = sh !== undefined ? 2 + 14 * (sh / maxShare) : 3
        // підпис частки посередині вільної ділянки ребра між колом «Запис» (r 48) і вузлом (r 34)
        const t = (48 + (R - 34 - 48) / 2) / R
        const mx = cx + (p.x - cx) * t, my = cy + (p.y - cy) * t
        return (
          <g key={n.type}>
            <line x1={cx} y1={cy} x2={p.x} y2={p.y} stroke={typeColor(n.type, g.node_types)} strokeOpacity={.55} strokeWidth={w} strokeLinecap="round" />
            {sh !== undefined && <g><rect x={mx - 31} y={my - 12} width={62} height={24} rx={8} fill="var(--surface)" stroke="var(--border)" />
              <text x={mx} y={my + 5} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--text)">{(sh * 100).toFixed(1)}%</text></g>}
          </g>
        )
      })}
      {(() => {
        // зв'язок «схожий» (запис → запис) — пунктирне кільце навколо вузла «Запис», підпис під ним
        const sh = shares?.['record__similar__record']
        const w = sh !== undefined ? 2 + 8 * (sh / maxShare) : 3
        // підпис у найширшому проміжку між ребрами, щоб не перетинався з ними та їхніми підписами
        const angs = others.map((n: any) => Math.atan2(pos[n.type].dy, pos[n.type].dx)).sort((a: number, b: number) => a - b)
        let ga = Math.PI / 2
        if (angs.length) {
          let best = -1
          angs.forEach((a: number, i: number) => {
            const nx = i + 1 < angs.length ? angs[i + 1] : angs[0] + 2 * Math.PI
            if (nx - a > best) { best = nx - a; ga = a + (nx - a) / 2 }
          })
        }
        const bx = cx + 132 * Math.cos(ga), by = cy + 132 * Math.sin(ga)
        return <g>
          <circle cx={cx} cy={cy} r={62} fill="none" stroke="var(--c1)" strokeOpacity={.6} strokeWidth={w} strokeDasharray="6 5" />
          <rect x={bx - 66} y={by - 12} width={132} height={24} rx={8} fill="var(--surface)" stroke="var(--c1)" strokeOpacity={.5} />
          <text x={bx} y={by + 5} textAnchor="middle" fontSize={13} fontWeight={700} fill="var(--c1)">схожий{sh !== undefined ? ` · ${(sh * 100).toFixed(1)}%` : ''}</text>
        </g>
      })()}
      {others.map((n: any) => {
        const p = pos[n.type]
        const lab = typeLabel(n.type, g.node_types)
        // підпис назовні від центру: праворуч — від лівого краю, ліворуч — від правого, вгорі й унизу — по центру
        const anchor = p.dx > 0.35 ? 'start' : p.dx < -0.35 ? 'end' : 'middle'
        const lx = p.x + p.dx * 44, ly = p.y + p.dy * 44 + (p.dy > 0.35 ? 12 : p.dy < -0.35 ? -16 : 0)
        return (
          <g key={n.type}>
            <circle cx={p.x} cy={p.y} r={34} fill={typeColor(n.type, g.node_types)} />
            <text x={p.x} y={p.y + 5} textAnchor="middle" fontSize={14} fontWeight={800} fill="#fff">{fmt(n.count)}</text>
            <text x={lx} y={ly} textAnchor={anchor} fontSize={14} fontWeight={700} fill="var(--text)">{lab.length > 24 ? lab.slice(0, 23) + '…' : lab}</text>
            <text x={lx} y={ly + 17} textAnchor={anchor} fontSize={12} fill="var(--muted)">{n.group === 'entity' ? 'сутність' : 'значення'}</text>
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
