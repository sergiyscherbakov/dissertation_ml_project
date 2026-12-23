/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useRef, useState } from 'react'
import { UploadCloud, Loader2, FileSpreadsheet, AlertTriangle, Database, ArrowRight, ShieldCheck } from 'lucide-react'
import { api, fmt, STATIC, type Dataset } from '../api'
import { LOCAL_FORMATS } from '../local'

function DefaultDataset({ onLoaded }: { onLoaded: (d: Dataset) => void }) {
  const [about, setAbout] = useState<any>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { fetch('data/about.json', { cache: 'no-cache' }).then(r => r.json()).then(setAbout).catch(() => setAbout({ collected: '' })) }, [])
  const open = async () => {
    setBusy(true); setErr(null)
    try { onLoaded(await api.demo()) } catch (e) { setErr((e as Error).message) } finally { setBusy(false) }
  }
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Датасет вакансій і резюме</h1>
          <p>Реальні вакансії й резюме різних професій (IT, продажі, фінанси, логістика, сфера послуг, виробництво та інші) з українських сайтів пошуку роботи, зібрані {about?.collected || '—'}. З них сформовано пари
            «кандидат — вакансія»: для кожної пари рахуються збіг навичок, досвіду, рівня й зарплати, а мітка відповідності визначається за близькістю
            повних текстів резюме і вакансії, якої серед ознак немає. Модель вчиться передбачати відповідність лише за структурованими ознаками.
            Персональні дані (імена, контакти, фото) не зберігались.</p>
        </div>
        <button className="btn primary big" disabled={busy || !about} onClick={open}>{busy ? <Loader2 className="spin" /> : <Database size={20} />} Відкрити датасет <ArrowRight size={20} /></button>
      </div>
      {err && <div className="alert err"><AlertTriangle size={22} /><div>{err}</div></div>}
      {about?.sources && <div className="grid g4">
        {about.sources.map((s: any) => (
          <div className="stat" key={s.name}><div className="label">{s.name}</div><div className="value">{fmt(s.total)}</div><div className="sub">вакансій {fmt(s.vacancy)}, резюме {fmt(s.resume)}</div></div>
        ))}
      </div>}
      {about?.tables && <div className="card mt">
        <h2>Таблиці датасету</h2>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>Таблиця</th><th>Рядків</th><th>Стовпців</th><th>Що містить</th></tr></thead>
          <tbody>{about.tables.map((t: any) => <tr key={t.name}><td>{t.name}</td><td className="num">{fmt(t.rows)}</td><td className="num">{fmt(t.cols)}</td><td>{t.note}</td></tr>)}</tbody></table></div>
      </div>}
    </>
  )
}

const FORMATS = ['CSV', 'TSV', 'TXT', 'XLSX', 'XLS', 'ODS', 'JSON', 'JSONL', 'YAML', 'XML', 'HTML', 'Parquet', 'Feather', 'ORC',
  'SQL-дамп', 'SQLite', 'NumPy', 'SPSS', 'Stata', 'SAS', 'ZIP', 'TAR', 'GZIP', 'зображення', 'будь-який текст']

type Source = 'default' | 'own'

export default function UploadView({ onLoaded }: { onLoaded: (d: Dataset) => void }) {
  const [src, setSrc] = useState<Source>(() => { try { return (localStorage.getItem('dataset_source') as Source) || 'default' } catch { return 'default' } })
  useEffect(() => { try { localStorage.setItem('dataset_source', src) } catch { /* сховище недоступне */ } }, [src])
  return (
    <>
      <div className="seg source-seg" role="radiogroup" aria-label="Джерело датасету">
        <button role="radio" aria-checked={src === 'default'} className={src === 'default' ? 'active' : ''} onClick={() => setSrc('default')}><Database size={18} /> Датасет за замовчуванням</button>
        <button role="radio" aria-checked={src === 'own'} className={src === 'own' ? 'active' : ''} onClick={() => setSrc('own')}><UploadCloud size={18} /> Завантажити свій</button>
      </div>
      {src === 'default' ? <DefaultDataset onLoaded={onLoaded} /> : <OwnDataset onLoaded={onLoaded} />}
    </>
  )
}

function OwnDataset({ onLoaded }: { onLoaded: (d: Dataset) => void }) {
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState(0)
  const [err, setErr] = useState<string | null>(null)

  const send = async (files: File[]) => {
    if (!files.length) return
    if (STATIC && files.reduce((t, f) => t + f.size, 0) > 100 * 1024 * 1024) { setErr('В онлайн-версії обсяг файлів до 100 МБ'); return }
    setBusy(true); setErr(null); setProgress(0)
    try {
      const d = await api.upload(files, setProgress)
      onLoaded(d)
    } catch (e) {
      setErr((e as Error).message)
    } finally { setBusy(false) }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Завантаження власного датасету</h1>
          {STATIC ? <p>Оберіть файли з комп'ютера. Система розпізнає формат, знайде таблиці, аркуші Excel і списки записів у JSON,
            порахує профіль кожного стовпця, пропуски, розподіли й кореляції та покаже дані у вкладці «Перегляд даних».</p>
          : <p>Файл будь-якого формату і будь-якої структури. Система сама розпізнає формат, знайде таблиці, аркуші, вкладені записи
            і покаже зміст. Далі конвеєр проведе дані через очищення, кодування ознак, розрахунок EES, побудову графу і навчання тришарової моделі.</p>}
        </div>
      </div>
      {STATIC && <div className="alert" style={{ marginBottom: 20 }}><ShieldCheck />
        Файли читаються у вашому браузері й нікуди не передаються. Навчання графової моделі на власному датасеті виконується в локальній версії
        (webapp\start.cmd), бо потребує сервера обробки. Після перезавантаження сторінки файли треба обрати ще раз.</div>}
      <div className={`drop ${over ? 'over' : ''}`}
        onClick={() => !busy && input.current?.click()}
        onDragOver={e => { e.preventDefault(); setOver(true) }}
        onDragLeave={() => setOver(false)}
        onDrop={e => { e.preventDefault(); setOver(false); send(Array.from(e.dataTransfer.files)) }}>
        {busy ? <Loader2 size={64} className="spin" color="var(--primary)" /> : <UploadCloud size={64} color="var(--primary)" />}
        <h2>{busy ? (STATIC ? 'Читання файлів' : progress < 1 ? `Передавання ${Math.round(progress * 100)}%` : 'Розпізнавання структури') : 'Перетягніть файли сюди'}</h2>
        <p>{busy ? 'Читання форматів, пошук таблиць і вкладених записів' : `або натисніть, щоб обрати. Можна кілька файлів одночасно, до ${STATIC ? 100 : 500} МБ`}</p>
        {busy && <div className="progress" style={{ maxWidth: 420, margin: '20px auto 0' }}><i style={{ width: `${Math.max(5, progress * 100)}%` }} /></div>}
        <div className="formats">{(STATIC ? LOCAL_FORMATS : FORMATS).map(f => <span key={f} className="chip">{f}</span>)}</div>
        <input ref={input} type="file" multiple hidden onChange={e => { send(Array.from(e.target.files || [])); e.target.value = '' }} />
      </div>
      {err && <div className="alert err mt"><AlertTriangle size={22} /><div>{err}</div></div>}
      {!STATIC && <div className="grid g3 mt">
        <div className="card">
          <FileSpreadsheet size={28} color="var(--c1)" />
          <h3 style={{ margin: '10px 0 6px' }}>Таблиці і бази</h3>
          <p className="note">CSV з автоматичним визначенням роздільника, Excel з усіма аркушами, SQL-дамп з усіма таблицями, SQLite, Parquet.</p>
        </div>
        <div className="card">
          <FileSpreadsheet size={28} color="var(--c4)" />
          <h3 style={{ margin: '10px 0 6px' }}>Вкладені структури</h3>
          <p className="note">JSON, YAML і XML показуються деревом, а списки однотипних записів автоматично розгортаються в таблиці.</p>
        </div>
        <div className="card">
          <FileSpreadsheet size={28} color="var(--c3)" />
          <h3 style={{ margin: '10px 0 6px' }}>Архіви і змішані дані</h3>
          <p className="note">ZIP і TAR розбираються пофайлово. Текст, зображення і невідомі двійкові файли теж показуються.</p>
        </div>
      </div>}
    </>
  )
}
