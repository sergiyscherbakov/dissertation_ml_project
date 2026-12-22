/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useState } from 'react'
import { Download, Trophy, Sigma, Search } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, Legend, ScatterChart, Scatter, ZAxis, Cell, LabelList } from 'recharts'
import { fmt, metricLabel, HEX, STATIC, type RunState } from '../api'
import { Projection } from './LayersView'

export default function ResultsView({ run }: { run: RunState }) {
  const r = run.result || {}
  const ees = r.ees
  const sup = r.mode === 'supervised'
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Результати і EES</h1>
          <p>{sup ? <>Порівняння моделей на тестовій вибірці, показник еквівалентності досвіду EES і прогноз для кожного запису.</> : <>Кластери, показник EES і таблиця записів.</>}</p>
        </div>
        <a className="btn primary big" href={`/api/runs/${run.id}/export`} download><Download size={20} /> Завантажити CSV</a>
      </div>
      {sup && <Supervised r={r} />}
      {!sup && <Unsupervised r={r} />}
      <EesPanel ees={ees} r={r} />
      <Records r={r} />
    </>
  )
}

function Supervised({ r }: { r: any }) {
  const cmp: any[] = r.comparison || []
  const keys = Object.keys(cmp[0] || {}).filter(k => k !== 'name' && k !== 'time')
  const best = cmp.find(c => c.name === r.best)
  const [cm, setCm] = useState<string>(r.best)
  return (
    <>
      <div className="grid g4">
        <div className="stat accent"><div className="label">Найкраща модель</div><div className="value" style={{ fontSize: '1.4rem' }}><Trophy size={22} style={{ verticalAlign: -3 }} /> {r.best}</div>
          <div className="sub">{metricLabel[r.metric]} {fmt(r.best_value)}</div></div>
        {keys.slice(0, 3).map(k => <div key={k} className="stat"><div className="label">{metricLabel[k] || k}, найкраща</div><div className="value">{fmt(best?.[k])}</div>
          <div className="sub">HGT {fmt(cmp.find(c => c.name.includes('HGT'))?.[k])}</div></div>)}
      </div>
      <div className="grid g2 mt wide1">
        <div className="card">
          <h2>Порівняння моделей</h2>
          <div className="table-wrap mt">
            <table className="data"><thead><tr><th>Модель</th>{keys.map(k => <th key={k}>{metricLabel[k] || k}</th>)}<th>Час, с</th></tr></thead>
              <tbody>{cmp.map(c => <tr key={c.name} className={c.name === r.best ? 'best' : ''}><td>{c.name}</td>{keys.map(k => <td key={k} className="num">{fmt(c[k])}</td>)}<td className="num">{fmt(c.time, 2)}</td></tr>)}</tbody></table>
          </div>
          <div style={{ height: 280, marginTop: 18 }}>
            <ResponsiveContainer>
              <BarChart data={cmp} margin={{ right: 10 }}>
                <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
                <XAxis dataKey="name" tick={{ fontSize: 13 }} /><YAxis width={52} domain={[0, 'auto']} tickFormatter={v => v.toFixed(2)} /><Tooltip formatter={(v: number) => fmt(v)} /><Legend />
                {keys.slice(0, 3).map((k, i) => <Bar key={k} dataKey={k} name={metricLabel[k] || k} fill={HEX[i]} radius={[4, 4, 0, 0]} />)}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        {r.roc ? (
          <div className="card">
            <h2>ROC-криві</h2>
            <p className="note" style={{ margin: '4px 0 10px' }}>Частка істинно позитивних проти хибно позитивних за різних порогів</p>
            <div style={{ height: 430 }}>
              <ResponsiveContainer>
                <LineChart margin={{ right: 10 }}>
                  <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
                  <XAxis dataKey="fpr" type="number" domain={[0, 1]} tickFormatter={v => v.toFixed(1)} /><YAxis dataKey="tpr" type="number" domain={[0, 1]} width={44} tickFormatter={v => v.toFixed(1)} />
                  <Tooltip formatter={(v: number) => fmt(v, 3)} /><Legend />
                  <Line data={[{ fpr: 0, tpr: 0 }, { fpr: 1, tpr: 1 }]} dataKey="tpr" stroke="var(--muted)" strokeDasharray="5 5" dot={false} name="випадкове вгадування" isAnimationActive={false} />
                  {Object.entries(r.roc).map(([name, pts]: any, i) => <Line key={name} data={pts} dataKey="tpr" name={name} stroke={HEX[i]} dot={false} strokeWidth={2.5} isAnimationActive={false} />)}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : r.scatter ? (
          <div className="card">
            <h2>Прогноз проти факту</h2>
            <div style={{ height: 430 }}>
              <ResponsiveContainer>
                <ScatterChart><CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="y" type="number" name="Факт" /><YAxis dataKey="pred" type="number" name="Прогноз" width={56} /><ZAxis range={[26, 26]} /><Tooltip />
                  <Scatter data={r.scatter} fill="var(--c1)" fillOpacity={.6} /></ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : <div className="card"><h2>Звіт за класами</h2><Report rows={r.report} /></div>}
      </div>
      {r.confusion && (
        <div className="grid g2 mt wide1">
          <div className="card">
            <div className="card-head"><h2>Матриця помилок</h2>
              <select className="input" value={cm} onChange={e => setCm(e.target.value)}>{Object.keys(r.confusion).map(k => <option key={k}>{k}</option>)}</select></div>
            <Confusion m={r.confusion[cm]} classes={r.classes} />
          </div>
          <div className="card"><h2>Звіт за класами</h2><p className="note" style={{ margin: '4px 0 12px' }}>Модель «{r.best}»</p><Report rows={r.report} /></div>
        </div>
      )}
      <EesExperience />
      {r.importance && (
        <div className="card mt">
          <h2>Важливість ознак</h2>
          <p className="note" style={{ margin: '4px 0 12px' }}>За деревною моделлю (зменшення неоднорідності у вузлах дерев)</p>
          <div style={{ height: Math.max(260, r.importance.length * 32) }}>
            <ResponsiveContainer>
              <BarChart data={r.importance} layout="vertical" margin={{ left: 10, right: 70 }}>
                <XAxis type="number" tickFormatter={v => v.toFixed(3)} /><YAxis type="category" dataKey="feature" width={280} tick={{ fontSize: 14 }} /><Tooltip formatter={(v: number) => fmt(v)} />
                <Bar dataKey="value" fill="var(--c4)" radius={[0, 6, 6, 0]}>
                  <LabelList dataKey="value" position="right" formatter={(v: number) => fmt(v, 3)} style={{ fontSize: 13, fontWeight: 600, fill: 'var(--text)' }} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </>
  )
}

// Як EES змінює оцінку достатності досвіду: кандидат проходить, якщо комерційний досвід + EES ≥ потрібного у вакансії
function EesExperience() {
  const [d, setD] = useState<any>(null)
  useEffect(() => {
    if (!STATIC) return
    fetch('data/about.json', { cache: 'no-cache' }).then(x => x.json()).then(a => setD(a.ees_experience || null)).catch(() => setD(null))
  }, [])
  if (!d) return null
  const pct = (v: number) => `${fmt(v * 100, 1)}%`
  return (
    <div className="card mt">
      <h2>Досвід з урахуванням EES</h2>
      <p className="note" style={{ margin: '4px 0 12px' }}>Досвіду кандидата достатньо для вакансії, якщо комерційний досвід плюс EES (академічний і проєктний досвід
        у роках комерційного еквівалента) не менший за потрібний у вакансії. Пар з указаним потрібним досвідом {fmt(d.pairs_with_requirement)}.</p>
      <div className="grid g4">
        <div className="stat"><div className="label">Достатньо без EES</div><div className="value">{pct(d.ok_without_ees)}</div></div>
        <div className="stat accent"><div className="label">Достатньо з EES</div><div className="value">{pct(d.ok_with_ees)}</div></div>
        <div className="stat"><div className="label">Середній EES</div><div className="value">{fmt(d.ees_mean, 3)}</div><div className="sub">максимум {fmt(d.ees_max, 2)}</div></div>
        <div className="stat"><div className="label">Кандидатів з EES &gt; 0,5</div><div className="value">{pct(d.ees_share_over_05)}</div></div>
      </div>
      <div style={{ height: 240, marginTop: 16 }}>
        <ResponsiveContainer>
          <BarChart data={d.groups} layout="vertical" margin={{ left: 10, right: 70 }}>
            <XAxis type="number" domain={[0, 1]} tickFormatter={v => `${Math.round(v * 100)}%`} />
            <YAxis type="category" dataKey="name" width={260} tick={{ fontSize: 14 }} />
            <Tooltip formatter={(v: number) => pct(v)} labelFormatter={(l: string) => `${l}, пар ${fmt(d.groups.find((g: any) => g.name === l)?.pairs)}`} />
            <Bar dataKey="match_rate" name="Частка пар з міткою «підходить»" fill="var(--c3)" radius={[0, 6, 6, 0]}>
              <LabelList dataKey="match_rate" position="right" formatter={(v: number) => pct(v)} style={{ fontSize: 13, fontWeight: 600, fill: 'var(--text)' }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="table-wrap mt"><table className="data"><thead><tr><th>Група пар</th><th>Пар</th><th>З міткою «підходить»</th></tr></thead>
        <tbody>{d.groups.map((g: any) => <tr key={g.name}><td>{g.name}</td><td className="num">{fmt(g.pairs)}</td><td className="num">{g.match_rate === null ? '—' : pct(g.match_rate)}</td></tr>)}</tbody></table></div>
    </div>
  )
}

function Report({ rows }: { rows: any[] }) {
  if (!rows) return null
  return (
    <div className="table-wrap"><table className="data"><thead><tr><th>Клас</th><th>Precision</th><th>Recall</th><th>F1</th><th>Записів</th></tr></thead>
      <tbody>{rows.map(x => <tr key={x.class}><td>{x.class}</td><td className="num">{fmt(x.precision)}</td><td className="num">{fmt(x.recall)}</td><td className="num">{fmt(x['f1-score'])}</td><td className="num">{fmt(x.support)}</td></tr>)}</tbody></table></div>
  )
}

function Confusion({ m, classes }: { m: number[][]; classes: string[] }) {
  const max = Math.max(...m.flat(), 1)
  const total = m.flat().reduce((a, b) => a + b, 0)
  const cell = Math.min(110, Math.floor(520 / m.length))
  return (
    <div style={{ overflow: 'auto' }}>
      <div style={{ display: 'grid', gridTemplateColumns: `120px repeat(${m.length}, ${cell}px)`, gap: 6, alignItems: 'center' }}>
        <div className="note" style={{ fontWeight: 700 }}>факт ↓ прогноз →</div>
        {classes.map(c => <div key={c} style={{ textAlign: 'center', fontWeight: 700 }}>{c}</div>)}
        {m.map((row, i) => [
          <div key={`l${i}`} style={{ fontWeight: 700 }}>{classes[i]}</div>,
          ...row.map((v, j) => (
            <div key={`${i}-${j}`} style={{ height: cell * .75, borderRadius: 12, display: 'grid', placeItems: 'center', background: i === j ? `rgba(18,161,80,${.15 + .85 * v / max})` : `rgba(211,58,58,${.08 + .8 * v / max})`, color: v / max > .5 ? '#fff' : 'var(--text)', fontWeight: 800, fontSize: '1.2rem' }}>
              <div style={{ textAlign: 'center' }}>{fmt(v)}<div style={{ fontSize: '.8rem', fontWeight: 600 }}>{fmt((100 * v) / total, 1)}%</div></div>
            </div>
          )),
        ])}
      </div>
    </div>
  )
}

function Unsupervised({ r }: { r: any }) {
  return (
    <div className="grid g2 wide1">
      <div className="card"><h2>Кластери у проєкції PCA</h2><Projection pts={r.projection} task="classification" /></div>
      <div className="card">
        <h2>Вибір кількості кластерів</h2>
        <div style={{ height: 300 }}>
          <ResponsiveContainer>
            <LineChart data={r.cluster?.scores || []}><CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="k" /><YAxis width={52} /><Tooltip /><Legend />
              <Line dataKey="silhouette" name="Силует" stroke="var(--c1)" strokeWidth={3} /></LineChart>
          </ResponsiveContainer>
        </div>
        {r.cluster_profile && (
          <div className="table-wrap mt"><table className="data"><thead><tr><th>Кластер</th><th>Записів</th>{r.cluster_profile.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{r.cluster_profile.rows.map((x: any) => <tr key={x.cluster}><td>{x.cluster}</td><td className="num">{fmt(x.size)}</td>{r.cluster_profile.columns.map((c: string) => <td key={c} className="num">{fmt(x[c], 3)}</td>)}</tr>)}</tbody></table></div>
        )}
      </div>
    </div>
  )
}

function EesPanel({ ees, r }: { ees: any; r: any }) {
  if (!ees) return null
  if (ees.available === false) return <div className="card mt"><div className="row"><Sigma color="var(--c3)" /><h2>Показник EES</h2></div><div className="alert mt">{ees.reason}</div></div>
  const comp = ['base', 'endorsement_factor', 'synergy', 'time_decay', 'threshold_bonus']
  const compUa: Record<string, string> = { base: 'Базовий досвід', endorsement_factor: 'Рекомендації', synergy: 'Синергія навичок', time_decay: 'Згасання в часі', threshold_bonus: 'Пороговий бонус', ees: 'EES' }
  const contribUa: Record<string, string> = { commercial: 'Комерційний досвід', freelance: 'Фриланс', internship: 'Стажування', project: 'Проєкти', open_source: 'Відкритий код' }
  return (
    <div className="card mt">
      <div className="card-head">
        <div className="row"><Sigma color="var(--c3)" size={26} /><div><h2>Показник еквівалентності досвіду EES</h2><p>Скільки років комерційного досвіду еквівалентні академічному і проєктному досвіду запису</p></div></div>
      </div>
      <div className="grid g4">
        <div className="stat accent"><div className="label">Середній EES</div><div className="value">{fmt(ees.stats.ees.mean, 3)}</div><div className="sub">років комерційного еквівалента</div></div>
        <div className="stat"><div className="label">Діапазон</div><div className="value" style={{ fontSize: '1.5rem' }}>{fmt(ees.stats.ees.min, 2)} до {fmt(ees.stats.ees.max, 2)}</div><div className="sub">обмеження зверху 5 років, досягли {fmt(ees.capped)}</div></div>
        <div className="stat"><div className="label">Стеки навичок</div><div className="value" style={{ fontSize: '1.5rem' }}>{fmt(ees.stacks.backend)} · {fmt(ees.stacks.ml)} · {fmt(ees.stacks.blockchain)}</div><div className="sub">backend · ML · blockchain</div></div>
        <div className="stat"><div className="label">Кореляція з наявним EES</div><div className="value">{ees.existing_corr != null ? fmt(ees.existing_corr, 3) : '—'}</div><div className="sub">{ees.as_feature ? 'EES додано до ознак моделей' : 'EES не використано як ознаку'}</div></div>
      </div>
      <div className="formula mt">EES = base<sup>0.8</sup> × endorsement_factor × synergy × time_decay × threshold_bonus, EES ≤ 5<br />
        base = Σ w<sub>тип</sub> · ln(1 + місяці), endorsement_factor = {ees.params.endorsement.base} + {ees.params.endorsement.multiplier} · (1 − e<sup>−{ees.params.endorsement.decay_rate}·рекомендації</sup>), time_decay = e<sup>−{ees.params.time_decay_rate}·років тому</sup></div>
      <div className="grid g3 mt">
        <div>
          <h3 style={{ marginBottom: 10 }}>Розподіл EES</h3>
          <div style={{ height: 260 }}>
            <ResponsiveContainer>
              <BarChart data={ees.hist.map((h: any) => ({ ...h, name: `${h.x0.toFixed(2)}` }))}><CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="name" tick={{ fontSize: 12 }} /><YAxis width={48} /><Tooltip formatter={(v: number) => [fmt(v), 'Записів']} />
                <Bar dataKey="count" fill="var(--c3)" radius={[4, 4, 0, 0]} /></BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div>
          <h3 style={{ marginBottom: 10 }}>Множники формули, середні</h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {comp.map(k => <div key={k} className="row" style={{ fontSize: '1rem' }}><span style={{ flex: 1 }}>{compUa[k]}</span><b>{fmt(ees.stats[k].mean, 3)}</b><span className="note">({fmt(ees.stats[k].min, 2)} до {fmt(ees.stats[k].max, 2)})</span></div>)}
          </div>
          <h3 style={{ margin: '18px 0 10px' }}>Внесок видів досвіду в base</h3>
          {Object.entries(ees.contrib_mean).map(([k, v]: any) => <div key={k} style={{ marginBottom: 8 }}><div className="row"><span style={{ flex: 1 }}>{contribUa[k] || k}</span><b>{fmt(v, 3)}</b></div>
            <div className="bar"><i style={{ width: `${Math.min(100, (100 * v) / Math.max(...(Object.values(ees.contrib_mean) as number[]), 1e-6))}%`, background: 'var(--c3)' }} /></div></div>)}
        </div>
        <div>
          <h3 style={{ marginBottom: 10 }}>Зіставлення стовпців</h3>
          <div className="table-wrap" style={{ maxHeight: 260 }}><table className="data"><tbody>{ees.mapping.map((m: any) => <tr key={m.role}><td>{m.label}</td><td style={{ color: m.column ? undefined : 'var(--muted)' }}>{m.column || 'не знайдено'}</td></tr>)}</tbody></table></div>
          {r.ees_by_class && <><h3 style={{ margin: '18px 0 10px' }}>Середній EES за класами</h3>
            <div style={{ height: 160 }}><ResponsiveContainer><BarChart data={r.ees_by_class}><XAxis dataKey="class" /><YAxis width={40} domain={[0, 'auto']} /><Tooltip formatter={(v: number) => fmt(v, 3)} />
              <Bar dataKey="mean" name="EES" radius={[6, 6, 0, 0]} label={{ position: 'top', formatter: (v: number) => fmt(v, 3), fontSize: 13 }}>{r.ees_by_class.map((_: any, i: number) => <Cell key={i} fill={HEX[i % HEX.length]} />)}</Bar></BarChart></ResponsiveContainer></div></>}
          {r.ees_target_corr != null && <div className="alert info mt">Кореляція EES з ціллю {fmt(r.ees_target_corr, 3)}</div>}
        </div>
      </div>
    </div>
  )
}

function Records({ r }: { r: any }) {
  const rec = r.records
  const [q, setQ] = useState('')
  const rows = useMemo(() => !rec ? [] : q ? rec.rows.filter((x: any[]) => x.some(v => String(v).toLowerCase().includes(q.toLowerCase()))) : rec.rows, [rec, q])
  if (!rec) return null
  return (
    <div className="card mt">
      <div className="card-head">
        <div><h2>Результат для кожного запису</h2><p>Показано {fmt(Math.min(rec.rows.length, rows.length))} з {fmt(rec.total)}. Повна таблиця в CSV.</p></div>
        <div className="row" style={{ position: 'relative' }}><Search size={18} style={{ position: 'absolute', left: 12, color: 'var(--muted)' }} />
          <input className="search" style={{ paddingLeft: 38 }} placeholder="Пошук" value={q} onChange={e => setQ(e.target.value)} /></div>
      </div>
      <div className="table-wrap">
        <table className="data"><thead><tr>{rec.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
          <tbody>{rows.map((x: any[], i: number) => <tr key={i}>{x.map((v, j) => <td key={j} className={typeof v === 'number' ? 'num' : ''} style={rec.columns[j] === 'EES' ? { fontWeight: 800, color: 'var(--c3)' } : undefined}>{typeof v === 'number' ? fmt(v) : String(v ?? '—')}</td>)}</tr>)}</tbody></table>
      </div>
    </div>
  )
}
