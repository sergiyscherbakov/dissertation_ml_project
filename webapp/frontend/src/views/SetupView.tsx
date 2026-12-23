import { useEffect, useState } from 'react'
import { Play, Loader2, AlertTriangle, Target, Sigma, Network, FolderOpen } from 'lucide-react'
import { api, fmt, kindLabel, STATIC, type Dataset, type PartContent } from '../api'
import { isLocal } from '../local'

interface FileRow { name: string; rows: number; cols: number; note?: string }

export default function SetupView({ ds, partIdx, setPartIdx, onStart }: { ds: Dataset; partIdx: number; setPartIdx: (i: number) => void; onStart: (id: string) => void }) {
  const tables = ds.parts.filter(p => p.kind === 'table')
  const idx = ds.parts[partIdx]?.kind === 'table' ? partIdx : tables[0]?.index
  const [c, setC] = useState<PartContent | null>(null)
  const [target, setTarget] = useState<string>('')
  const [task, setTask] = useState<string>('classification')
  const [exclude, setExclude] = useState<string[]>([])
  const [epochs, setEpochs] = useState(40)
  const [hidden, setHidden] = useState(32)
  const [heads, setHeads] = useState(4)
  const [knn, setKnn] = useState(6)
  const [valueTypes, setValueTypes] = useState(3)
  const [eesFeature, setEesFeature] = useState(true)
  const [roles, setRoles] = useState<{ role: string; label: string }[]>([])
  const [eesMap, setEesMap] = useState<Record<string, string>>({})
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [files, setFiles] = useState<FileRow[] | null>(null)

  // файли датасету: за замовчуванням — CSV з data/real (опис у about.json), власний — таблиці, прочитані з файлів
  useEffect(() => {
    const own = ds.parts.filter(p => p.kind === 'table').map(p => ({ name: p.name, rows: p.rows || 0, cols: p.cols || 0 }))
    if (isLocal(ds.id)) { setFiles(own); return }
    fetch('data/about.json', { cache: 'no-cache' }).then(r => r.json()).then(a => setFiles(a.tables?.length ? a.tables : own)).catch(() => setFiles(own))
  }, [ds.id, ds.parts])
  useEffect(() => { api.eesRoles().then(setRoles).catch(() => setRoles([])) }, [])
  useEffect(() => {
    if (idx === undefined) return
    if (idx !== partIdx) setPartIdx(idx)
    api.part(ds.id, idx).then(async p => {
      setC(p)
      setTarget(p.suggest?.target || '')
      setTask(p.suggest?.task || 'classification')
      setExclude([])
      setEesMap({})
      const cfg = STATIC ? await api.config().catch(() => null) : null
      if (cfg) {
        setTarget(cfg.target || ''); setTask(cfg.task || 'classification'); setExclude(cfg.exclude || [])
        setEpochs(cfg.epochs); setHidden(cfg.hidden); setHeads(cfg.heads); setKnn(cfg.knn); setValueTypes(cfg.value_types)
        setEesFeature(cfg.ees_feature !== false)
      }
    })
  }, [ds.id, idx])

  const start = async () => {
    setBusy(true); setErr(null)
    try {
      const custom = Object.fromEntries(Object.entries(eesMap).filter(([, v]) => v !== 'auto').map(([k, v]) => [k, v === 'none' ? null : v]))
      const r = await api.startRun({
        dataset_id: ds.id, part: idx, target: target || null, task: target ? task : null, epochs, hidden, heads, layers: 3,
        knn, value_types: valueTypes, exclude, ees_feature: eesFeature, ees_map: Object.keys(custom).length ? custom : null,
      })
      onStart(r.id)
    } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }

  if (!tables.length) return <div className="empty">У датасеті немає таблиць для аналізу</div>
  const cols = c?.profile?.columns || []
  const numCols = cols.filter(x => x.kind === 'number' || x.kind === 'bool')
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Налаштування аналізу</h1>
          <p>Оберіть таблицю і цільовий стовпець. З ціллю виконується повний конвеєр з тришаровою графовою моделлю, без цілі розвідувальний аналіз
            з кластеризацією. Показник EES розраховується в обох режимах.</p>
        </div>
        <button className="btn primary big" disabled={busy || !c} onClick={start}>{busy ? <Loader2 className="spin" /> : <Play size={20} />} Запустити конвеєр</button>
      </div>
      {err && <div className="alert err" style={{ marginBottom: 20 }}><AlertTriangle />{err}</div>}
      {STATIC && <div className="alert" style={{ marginBottom: 20 }}><AlertTriangle />Онлайн-версія показує прогін моделі останньої версії на цьому датасеті з наведеними налаштуваннями. Змінити їх можна лише в локальній версії.</div>}
      <fieldset disabled={STATIC} style={{ border: 0, padding: 0, margin: 0, minWidth: 0 }}>
      <div className="grid g2">
        <div className="card">
          <div className="card-head"><div className="row"><Target color="var(--c1)" /><h2>Дані і ціль</h2></div></div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
            {files && files.length > 0 && <div className="field">
              <span className="row" style={{ gap: 8 }}><FolderOpen size={18} />Файли датасету{!isLocal(ds.id) && <code>data/real</code>}</span>
              <div className="table-wrap"><table className="data">
                <thead><tr><th>Файл</th><th className="num">Рядків</th><th className="num">Стовпців</th></tr></thead>
                <tbody>{files.map(f => <tr key={f.name} title={f.note || ''}><td>{f.name}</td><td className="num">{fmt(f.rows)}</td><td className="num">{fmt(f.cols)}</td></tr>)}</tbody>
              </table></div>
            </div>}
            <label className="field">Таблиця
              <select className="input" value={idx} onChange={e => setPartIdx(Number(e.target.value))}>
                {tables.map(t => <option key={t.index} value={t.index}>{t.name} ({t.rows} × {t.cols})</option>)}
              </select>
            </label>
            <label className="field">Цільовий стовпець
              <span className="hint">Що модель має передбачати. Порожньо означає аналіз без учителя</span>
              <select className="input" value={target} onChange={e => {
                setTarget(e.target.value)
                const col = cols.find(x => x.name === e.target.value)
                if (col) setTask(col.kind === 'number' && col.unique > 15 ? 'regression' : 'classification')
              }}>
                <option value="">Без цілі (кластеризація)</option>
                {cols.map(x => <option key={x.name} value={x.name}>{x.name} · {kindLabel[x.kind] || x.kind} · унікальних {x.unique}</option>)}
              </select>
            </label>
            {target && (
              <div className="field">Тип задачі
                <div className="seg">
                  <button className={task === 'classification' ? 'active' : ''} onClick={() => setTask('classification')}>Класифікація</button>
                  <button className={task === 'regression' ? 'active' : ''} onClick={() => setTask('regression')}>Регресія</button>
                </div>
              </div>
            )}
            <div className="field">Вилучити стовпці з ознак
              <span className="hint">Ідентифікатори, ключі сутностей і витоки цілі вилучаються автоматично, тут можна додати свої</span>
              <div className="row" style={{ maxHeight: 220, overflowY: 'auto', gap: 8 }}>
                {cols.filter(x => x.name !== target).map(x => (
                  <button key={x.name} className={`chip ${exclude.includes(x.name) ? 'red' : ''}`} style={{ cursor: 'pointer' }}
                    onClick={() => setExclude(ex => ex.includes(x.name) ? ex.filter(e => e !== x.name) : [...ex, x.name])}>{x.name}</button>
                ))}
              </div>
            </div>
          </div>
        </div>
        <div>
          <div className="card">
            <div className="card-head"><div className="row"><Network color="var(--c4)" /><h2>Тришарова модель HGT</h2></div></div>
            <div className="grid g2">
              <Num label="Епох навчання" hint="Раннє зупинення через 15 епох без покращення" v={epochs} set={setEpochs} min={5} max={300} />
              <Num label="Прихований розмір" hint="Розмір представлення вузла" v={hidden} set={setHidden} min={8} max={256} step={8} />
              <Num label="Голів уваги" hint="Прихований розмір ділиться на кількість голів" v={heads} set={setHeads} min={1} max={8} />
              <Num label="Сусідів у графі" hint="Ребра record → similar → record" v={knn} set={setKnn} min={1} max={30} />
              <Num label="Типів вузлів значень" hint="Категорійні стовпці, що стають вузлами" v={valueTypes} set={setValueTypes} min={0} max={8} />
            </div>
          </div>
          <div className="card">
            <div className="card-head"><div className="row"><Sigma color="var(--c3)" /><h2>Показник EES</h2></div>
              <label className="row" style={{ fontWeight: 600 }}><input type="checkbox" checked={eesFeature} onChange={e => setEesFeature(e.target.checked)} style={{ width: 20, height: 20 }} /> Додати EES до ознак</label></div>
            <p className="note" style={{ marginBottom: 14 }}>Стовпці для формули визначаються автоматично за назвами. Якщо назви інші, зіставте їх вручну.</p>
            <div className="grid g2">
              {roles.map(r => (
                <label className="field" key={r.role} style={{ fontWeight: 600, fontSize: '.95rem' }}>{r.label}
                  <select className="input" value={eesMap[r.role] || 'auto'} onChange={e => setEesMap(m => ({ ...m, [r.role]: e.target.value }))}>
                    <option value="auto">Автоматично</option>
                    <option value="none">Не використовувати</option>
                    {numCols.map(x => <option key={x.name} value={x.name}>{x.name}</option>)}
                  </select>
                </label>
              ))}
            </div>
          </div>
        </div>
      </div>
      </fieldset>
    </>
  )
}

function Num({ label, hint, v, set, min, max, step = 1 }: { label: string; hint: string; v: number; set: (n: number) => void; min: number; max: number; step?: number }) {
  const [text, setText] = useState(String(v))
  useEffect(() => { setText(String(v)) }, [v])
  const commit = () => {
    const n = Math.max(min, Math.min(max, Math.round(Number(text)) || min))
    set(n)
    setText(String(n))
  }
  return (
    <label className="field">{label}<span className="hint">{hint}, від {min} до {max}</span>
      <input className="input" type="number" value={text} min={min} max={max} step={step}
        onFocus={e => e.target.select()} onChange={e => setText(e.target.value)} onBlur={commit}
        onKeyDown={e => { if (e.key === 'Enter') commit() }} style={{ minWidth: 0 }} />
    </label>
  )
}
