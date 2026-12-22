/* eslint-disable @typescript-eslint/no-explicit-any */
import { useState } from 'react'
import { ArrowRight, Info, Loader2 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, ScatterChart, Scatter, ZAxis, Cell, Legend } from 'recharts'
import { fmt, HEX, type RunState } from '../api'
import { edgeColor, edgeLabel, typeLabel } from '../components/graphUtil'

export default function LayersView({ run }: { run: RunState }) {
  const L = run.result?.layers
  const live = run.result?.live_layers
  const g = run.result?.graph
  const nL = L?.n_layers || live?.share?.length || 3
  const [sel, setSel] = useState(nL) // 0 вхід, 1..3 шари HGT, nL+1 класифікатор
  const nt = g?.node_types
  const layerInfo = L?.layers?.[Math.min(sel, nL)]
  const hidden = run.stages.find(s => s.id === 'gnn')?.details?.hidden ?? 32
  const heads = run.stages.find(s => s.id === 'gnn')?.details?.heads ?? 4
  const blocks = [
    { t: 'Вхід', n: 'Проєкція ознак', m: `Лінійний шар для кожного типу вузлів → ${hidden}` },
    ...Array.from({ length: nL }, (_, i) => ({ t: `Шар ${i + 1}`, n: `HGT ${i + 1}`, m: `Увага за ${g?.edge_types?.length ?? ''} типами ребер, ${heads} голови` })),
    { t: 'Вихід', n: 'Класифікатор', m: 'Представлення запису + сирі ознаки → прогноз' },
  ]
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Три шари моделі</h1>
          <p>Модель HGT (Heterogeneous Graph Transformer) передає повідомлення графом тричі. На кожному шарі запис збирає інформацію від сусідів,
            а механізм уваги вирішує, якому сусіду і якому типу зв'язку дати більшу вагу. Оберіть блок, щоб побачити, що відбувається саме на ньому.</p>
        </div>
      </div>
      <div className="card">
        <div className="arch">
          {blocks.map((b, i) => (
            <div key={i} style={{ display: 'flex', flex: '1 0 150px' }}>
              <button className={`arch-block ${sel === i ? 'active' : ''}`} onClick={() => setSel(i)} style={{ flex: 1 }}>
                <div className="lt">{b.t}</div><div className="ln">{b.n}</div><div className="lm">{b.m}</div>
                {L?.layers?.[i] && i <= nL && <div className="chip green" style={{ marginTop: 10 }}>{L.layers[i].probe_label.replace(' лінійного зонда', '')} {fmt(L.layers[i].probe, 3)}</div>}
              </button>
              {i < blocks.length - 1 && <div className="arch-arrow"><ArrowRight size={24} /></div>}
            </div>
          ))}
        </div>
      </div>

      {!L && (
        <div className="card">
          <div className="card-head"><div><h2>Навчання триває{live ? `, епоха ${live.epoch}` : ''}</h2><p>Частка уваги за типами ребер на кожному шарі оновлюється після кожної епохи</p></div><Loader2 className="spin" /></div>
          {live && <LiveShares live={live} nt={nt} />}
        </div>
      )}

      {L && sel <= nL && layerInfo && (
        <>
          <div className="grid g4 mt">
            <div className="stat accent"><div className="label">{layerInfo.title}</div><div className="value">{fmt(layerInfo.probe, 3)}</div><div className="sub">{layerInfo.probe_label}</div></div>
            <div className="stat"><div className="label">Розмір представлення</div><div className="value">{layerInfo.dim}</div><div className="sub">ознак на вузол</div></div>
            <div className="stat"><div className="label">Середня норма</div><div className="value">{fmt(layerInfo.norm, 3)}</div><div className="sub">довжина вектора запису</div></div>
            <div className="stat"><div className="label">Активних нейронів</div><div className="value">{fmt(layerInfo.active * 100, 1)}%</div><div className="sub">значення більше нуля</div></div>
          </div>
          <div className="grid g2 mt wide1">
            <div className="card">
              <h2>Представлення записів</h2>
              <p className="note" style={{ margin: '4px 0 10px' }}>Проєкція PCA векторів записів після блоку «{layerInfo.title}». Колір відповідає {run.task === 'regression' ? 'значенню цілі' : 'класу'}. Що далі розведені групи, то легше класифікатору.</p>
              <Projection pts={layerInfo.projection} task={run.task} classes={run.result?.classes} />
            </div>
            <div className="card">
              <h2>Як змінюється роздільність</h2>
              <p className="note" style={{ margin: '4px 0 10px' }}>{layerInfo.probe_label} на тестовій вибірці для представлень після кожного блоку</p>
              <div style={{ height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={L.layers.map((l: any) => ({ name: l.title, v: l.probe }))}>
                    <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
                    <XAxis dataKey="name" /><YAxis domain={[(min: number) => Math.max(0, Math.floor((min - 0.03) * 100) / 100), (max: number) => Math.min(1, Math.ceil((max + 0.01) * 100) / 100)]} width={60} tickFormatter={v => v.toFixed(3)} /><Tooltip formatter={(v: number) => fmt(v)} />
                    <Bar dataKey="v" name={layerInfo.probe_label} radius={[6, 6, 0, 0]} label={{ position: 'top', formatter: (v: number) => v.toFixed(3), fontSize: 14, fill: 'var(--text)' }}>
                      {L.layers.map((_: any, i: number) => <Cell key={i} fill={i === sel ? 'var(--c1)' : 'var(--border)'} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
          {sel > 0 && layerInfo.attention && (
            <>
              <div className="grid g2 mt wide1">
                <div className="card">
                  <h2>Частка уваги за типами ребер</h2>
                  <p className="note" style={{ margin: '4px 0 12px' }}>Скільки інформації запис бере через кожен зв'язок на шарі {sel}. Сума по записах дорівнює 100%.</p>
                  <HBars data={layerInfo.attention.filter((a: any) => a.dst === 'record').map((a: any) => ({ name: edgeLabel(a.edge, nt), v: a.share * 100, key: a.edge }))} nt={nt} unit="%" />
                </div>
                <div className="card">
                  <h2>Апріорні ваги зв'язків</h2>
                  <p className="note" style={{ margin: '4px 0 12px' }}>Параметр μ кожного типу ребер (p_rel), який модель навчає. Множиться на оцінку уваги перед нормуванням.</p>
                  <HBars data={layerInfo.prior.map((p: any) => ({ name: edgeLabel(p.edge, nt), v: p.value, key: p.edge }))} nt={nt} />
                </div>
              </div>
              <div className="grid g2 mt wide1">
                <div className="card">
                  <h2>Статистика ваг уваги ребер</h2>
                  <p className="note" style={{ margin: '4px 0 12px' }}>Середня, найбільша вага окремого ребра і розкид на шарі {sel}</p>
                  <div className="table-wrap" style={{ maxHeight: 420 }}>
                    <table className="data"><thead><tr><th>Тип ребер</th><th>Середня</th><th>Найбільша</th><th>СКВ</th></tr></thead>
                      <tbody>{layerInfo.attention.map((a: any) => <tr key={a.edge}><td>{edgeLabel(a.edge, nt)}</td><td className="num">{a.mean.toFixed(4)}</td><td className="num">{a.max.toFixed(4)}</td><td className="num">{a.std.toFixed(4)}</td></tr>)}</tbody></table>
                  </div>
                </div>
                <div className="card">
                  <h2>Ворота пропуску</h2>
                  <p className="note" style={{ margin: '4px 0 12px' }}>Частка нового повідомлення в представленні вузла після шару {sel}. Решта береться з попереднього шару.</p>
                  <HBars data={layerInfo.skip.map((s: any) => ({ name: typeLabel(s.node, nt), v: s.value * 100, key: s.node }))} nt={nt} unit="%" single />
                </div>
              </div>
            </>
          )}
          {sel === 0 && (
            <div className="grid g2 mt wide1">
              <div className="card"><h2>Ваги ознак у вхідній проєкції</h2><p className="note" style={{ margin: '4px 0 12px' }}>Середній модуль ваги лінійного шару для кожної ознаки запису</p>
                <HBars data={L.proj_weights.map((f: any) => ({ name: f.feature, v: f.value }))} single /></div>
              <div className="card"><h2>Внесок ознак у прогноз</h2><p className="note" style={{ margin: '4px 0 12px' }}>Середній модуль градієнта виходу моделі за ознакою на тестових записах</p>
                <HBars data={L.saliency.map((f: any) => ({ name: f.feature, v: f.value }))} single color="var(--c3)" /></div>
            </div>
          )}
          <div className="grid g2 mt wide1">
            <div className="card"><h2>Еволюція частки уваги</h2><p className="note" style={{ margin: '4px 0 12px' }}>Як під час навчання змінювалась частка уваги за зв'язками на шарі {Math.max(sel, 1)}</p>
              <History data={L.share_history} prefix={`L${Math.max(sel, 1)}·`} nt={nt} pct /></div>
            <div className="card"><h2>Еволюція апріорних ваг</h2><p className="note" style={{ margin: '4px 0 12px' }}>Параметри μ типів ребер на шарі {Math.max(sel, 1)} по епохах</p>
              <History data={L.prior_history} prefix={`L${Math.max(sel, 1)}·`} nt={nt} /></div>
          </div>
        </>
      )}
      {L && sel === nL + 1 && (
        <div className="grid g2 mt wide1">
          <div className="card">
            <h2>Класифікатор</h2>
            <p className="note" style={{ margin: '8px 0 14px' }}>Вектор запису після шару {nL} ({hidden} ознак) з'єднується з вихідними ознаками і проходить два лінійні шари з GELU і Dropout 0,3.</p>
            <div className="formula">[h<sub>запис</sub><sup>({nL})</sup> ‖ x<sub>запис</sub>] → Linear → GELU → Dropout → Linear → {run.task === 'regression' ? 'значення' : 'ймовірність'}</div>
            <div className="row mt">{Object.entries(run.result?.gnn?.test || {}).map(([k, v]) => <span key={k} className="chip blue">{k} {fmt(v as number)}</span>)}</div>
          </div>
          <div className="card"><h2>Внесок ознак у прогноз</h2><p className="note" style={{ margin: '4px 0 12px' }}>Середній модуль градієнта виходу за кожною ознакою</p>
            <HBars data={L.saliency.map((f: any) => ({ name: f.feature, v: f.value }))} single color="var(--c3)" /></div>
        </div>
      )}
    </>
  )
}

function LiveShares({ live, nt }: { live: any; nt: any[] }) {
  return (
    <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit, minmax(420px, 1fr))' }}>
      {live.share.map((s: Record<string, number>, i: number) => (
        <div key={i}>
          <h3 style={{ marginBottom: 8 }}>Шар {i + 1}</h3>
          <HBars data={Object.entries(s).map(([k, v]) => ({ name: edgeLabel(k, nt), v: v * 100, key: k }))} nt={nt} unit="%" compact />
        </div>
      ))}
    </div>
  )
}

function HBars({ data, nt, unit = '', single, color, compact }: { data: { name: string; v: number; key?: string }[]; nt?: any[]; unit?: string; single?: boolean; color?: string; compact?: boolean }) {
  const rows = [...data].sort((a, b) => b.v - a.v)
  return (
    <div style={{ height: Math.max(160, rows.length * (compact ? 30 : 36) + 20) }}>
      <ResponsiveContainer>
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 40 }}>
          <XAxis type="number" tickFormatter={v => fmt(v, 2)} />
          <YAxis type="category" dataKey="name" width={compact ? 230 : 270} tick={{ fontSize: compact ? 12 : 14 }} />
          <Tooltip formatter={(v: number) => [`${fmt(v, 4)}${unit}`, 'Значення']} />
          <Bar dataKey="v" radius={[0, 6, 6, 0]} label={{ position: 'right', formatter: (v: number) => `${fmt(v, unit ? 1 : 3)}${unit}`, fontSize: 13, fill: 'var(--text-2)' }}>
            {rows.map((r, i) => <Cell key={i} fill={single ? (color || 'var(--c1)') : r.key ? edgeColor(r.key, nt) : HEX[i % HEX.length]} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function History({ data, prefix, nt, pct }: { data: any[]; prefix: string; nt?: any[]; pct?: boolean }) {
  if (!data?.length) return <div className="empty">Немає даних</div>
  const keys = Object.keys(data[0]).filter(k => k.startsWith(prefix))
  const rows = pct ? data.map(r => Object.fromEntries(Object.entries(r).map(([k, v]) => [k, k === 'epoch' ? v : (v as number) * 100]))) : data
  return (
    <div style={{ height: 320 }}>
      <ResponsiveContainer>
        <LineChart data={rows} margin={{ right: 10 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
          <XAxis dataKey="epoch" /><YAxis width={56} tickFormatter={v => fmt(v, 2)} /><Tooltip formatter={(v: number) => fmt(v, 3)} />
          <Legend formatter={(v: string) => edgeLabel(v.replace(prefix, ''), nt)} wrapperStyle={{ fontSize: 13 }} />
          {keys.map(k => <Line key={k} dataKey={k} stroke={edgeColor(k.replace(prefix, ''), nt)} dot={false} strokeWidth={2.5} isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}

export function Projection({ pts, task, classes }: { pts: any[]; task: string | null; classes?: string[] }) {
  if (!pts?.length) return <div className="empty"><Info /> Немає точок</div>
  if (task === 'regression') {
    const vals = pts.map(p => Number(p.c))
    const lo = Math.min(...vals), hi = Math.max(...vals)
    return (
      <div style={{ height: 360 }}>
        <ResponsiveContainer>
          <ScatterChart margin={{ right: 10 }}>
            <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
            <XAxis dataKey="x" type="number" name="PC1" tickFormatter={v => v.toFixed(1)} /><YAxis dataKey="y" type="number" name="PC2" width={50} tickFormatter={v => v.toFixed(1)} /><ZAxis range={[28, 28]} />
            <Scatter data={pts}>{pts.map((p, i) => { const t = (Number(p.c) - lo) / ((hi - lo) || 1); return <Cell key={i} fill={`hsl(${220 - 200 * t}, 75%, 50%)`} /> })}</Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    )
  }
  const groups = Array.from(new Set(pts.map(p => p.c))).sort()
  return (
    <div style={{ height: 360 }}>
      <ResponsiveContainer>
        <ScatterChart margin={{ right: 10 }}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
          <XAxis dataKey="x" type="number" name="PC1" tickFormatter={v => v.toFixed(1)} /><YAxis dataKey="y" type="number" name="PC2" width={50} tickFormatter={v => v.toFixed(1)} /><ZAxis range={[30, 30]} />
          <Tooltip /><Legend />
          {groups.map((gname, i) => <Scatter key={String(gname)} name={classes ? `клас «${classes[Number(gname)] ?? gname}»` : `кластер ${gname}`} data={pts.filter(p => p.c === gname)} fill={HEX[i % HEX.length]} fillOpacity={.75} />)}
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}
