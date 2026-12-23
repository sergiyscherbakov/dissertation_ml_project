import { useEffect, useRef, useState } from 'react'
import { Upload, Database, SlidersHorizontal, Workflow, Layers, Share2, Trophy, BookOpen, Network, Moon, Sun, Server, UserCheck, Table2, ChevronLeft, ChevronRight, LogOut, Bug } from 'lucide-react'
import { api, STATIC, type Dataset, type RunState, type Epoch, type LogLine } from './api'
import UploadView from './views/UploadView'
import DatasetView from './views/DatasetView'
import SetupView from './views/SetupView'
import PipelineView from './views/PipelineView'
import LayersView from './views/LayersView'
import GraphView from './views/GraphView'
import ResultsView from './views/ResultsView'
import ResearchView from './views/ResearchView'
import CandidateView from './views/CandidateView'
import DataView from './views/DataView'
import { isLocal } from './local'

export type Page = 'upload' | 'dataset' | 'setup' | 'pipeline' | 'graph' | 'layers' | 'results' | 'candidate' | 'data' | 'research'

export default function App() {
  const [page, setPage] = useState<Page>('upload')
  const [ds, setDs] = useState<Dataset | null>(null)
  const [partIdx, setPartIdx] = useState(0)
  const [runId, setRunId] = useState<string | null>(null)
  const [run, setRun] = useState<RunState | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)
  const [theme, setTheme] = useState<string>(() => { try { return localStorage.getItem('theme') || '' } catch { return '' } })
  const [collapsed, setCollapsed] = useState<boolean>(() => { try { return localStorage.getItem('sidebar') === 'collapsed' } catch { return false } })
  useEffect(() => { try { localStorage.setItem('sidebar', collapsed ? 'collapsed' : 'open') } catch { /* сховище недоступне */ } }, [collapsed])
  const logs = useRef<LogLine[]>([])
  const epochs = useRef<Epoch[]>([])

  useEffect(() => {
    if (theme) document.documentElement.setAttribute('data-theme', theme)
    else document.documentElement.removeAttribute('data-theme')
    try { localStorage.setItem('theme', theme) } catch { /* сховище недоступне */ }
  }, [theme])

  // відновлення датасету і запуску після перезавантаження сторінки
  useEffect(() => {
    let saved: { ds?: string; part?: number; run?: string; page?: Page } = {}
    try { saved = JSON.parse(localStorage.getItem('session') || '{}') } catch { /* немає збереженого стану */ }
    if (!saved.ds) return
    api.dataset(saved.ds).catch(() => null).then(d => {
      if (!d) return
      setDs(d)
      setPartIdx(saved.part ?? 0)
      if (saved.run) api.runExists(saved.run).then(ok => { if (ok) setRunId(saved.run!) }).catch(() => undefined)
      if (saved.page) setPage(saved.page)
    }).catch(() => undefined)
  }, [])
  useEffect(() => {
    try { localStorage.setItem('session', JSON.stringify({ ds: ds?.id, part: partIdx, run: runId, page })) } catch { /* сховище недоступне */ }
  }, [ds, partIdx, runId, page])

  useEffect(() => {
    const ping = () => api.health().then(() => setOnline(true)).catch(() => setOnline(false))
    ping()
    const t = setInterval(ping, 10000)
    return () => clearInterval(t)
  }, [])

  useEffect(() => {
    if (!runId) return
    let stop = false
    logs.current = []
    epochs.current = []
    const tick = async () => {
      try {
        const s = await api.run(runId, logs.current.length, epochs.current.length)
        logs.current = logs.current.concat(s.logs)
        epochs.current = epochs.current.concat(s.epochs)
        setRun({ ...s, logs: logs.current, epochs: epochs.current })
        if (['done', 'error', 'cancelled'].includes(s.status)) return
      } catch { /* повтор на наступному такті */ }
      if (!stop) setTimeout(tick, 800)
    }
    tick()
    return () => { stop = true }
  }, [runId])

  // власний датасет в онлайн-версії лише переглядається: навчання потребує сервера обробки
  const trainable = !(STATIC && ds && isLocal(ds.id))
  const hasTable = !!ds?.parts.some(p => p.kind === 'table') && trainable
  const supervised = !!run?.target
  const finished = run?.status === 'done'
  const steps: { id: Page; label: string; icon: React.ReactNode; enabled: boolean; done?: boolean }[] = [
    { id: 'upload', label: 'Завантаження', icon: <Upload size={20} />, enabled: true, done: !!ds },
    { id: 'dataset', label: 'Зміст датасету', icon: <Database size={20} />, enabled: !!ds, done: !!ds && page !== 'dataset' && !!run },
    { id: 'setup', label: 'Налаштування', icon: <SlidersHorizontal size={20} />, enabled: hasTable, done: !!run },
    { id: 'pipeline', label: 'Конвеєр обробки', icon: <Workflow size={20} />, enabled: !!run, done: finished },
    { id: 'graph', label: 'Граф і зв\'язки', icon: <Share2 size={20} />, enabled: !!run?.result?.graph },
    { id: 'layers', label: 'Три шари моделі', icon: <Layers size={20} />, enabled: supervised && (!!run?.result?.live_layers || !!run?.result?.layers) },
    { id: 'results', label: 'Результати і EES', icon: <Trophy size={20} />, enabled: finished },
    { id: 'candidate', label: 'Оцінка кандидата', icon: <UserCheck size={20} />, enabled: finished && supervised },
  ]

  return (
    <div className={`app ${collapsed ? 'collapsed' : ''}`}>
      <aside className="sidebar">
        <button className="collapse-btn" onClick={() => setCollapsed(!collapsed)} aria-expanded={!collapsed}
          aria-label={collapsed ? 'Розгорнути меню' : 'Згорнути меню'} title={collapsed ? 'Розгорнути меню' : 'Згорнути меню'}>
          {collapsed ? <ChevronRight size={20} /> : <ChevronLeft size={20} />}
        </button>
        <div className="brand">
          <div className="brand-logo"><Network size={26} /></div>
          <div className="brand-text"><b>Аналіз датасетів</b><span>Гетерогенна графова модель</span></div>
        </div>
        <nav className="nav">
          <div className="nav-label">Процес</div>
          {steps.map((s, i) => (
            <button key={s.id} disabled={!s.enabled} title={s.label} className={`${page === s.id ? 'active' : ''} ${s.done ? 'done' : ''}`} onClick={() => setPage(s.id)}>
              <span className="num">{i + 1}</span>{s.icon}<span className="lbl">{s.label}</span>
            </button>
          ))}
          <div className="nav-label" style={{ marginTop: 14 }}>Дані</div>
          <button title="Перегляд даних" className={page === 'data' ? 'active' : ''} onClick={() => setPage('data')}>
            <span className="num"><Table2 size={15} /></span><span className="lbl">Перегляд даних</span>
          </button>
          <div className="nav-label" style={{ marginTop: 14 }}>Дисертація</div>
          <button title="Модель v9" className={page === 'research' ? 'active' : ''} onClick={() => setPage('research')}>
            <span className="num"><BookOpen size={15} /></span><span className="lbl">Модель v9</span>
          </button>
        </nav>
        <div className="side-foot">
          {STATIC ? <a className="btn" href="logout.php" title="Вийти"><LogOut size={18} /><span className="lbl">Вийти</span></a> : <div className="row server-row">
            <Server size={16} />
            <span className="lbl">Сервер</span>
            <span className={`chip ${online ? 'green' : online === false ? 'red' : ''}`}>{online ? 'працює' : online === false ? 'недоступний' : 'перевірка'}</span>
          </div>}
          {STATIC && <a className="btn" title="Повідомити про баг" href={`/report-bug.php?from=${encodeURIComponent(location.href)}`}><Bug size={18} /><span className="lbl">Повідомити про баг</span></a>}
          {ds && <div className="lbl">Файлів {ds.files.length}, частин {ds.parts.length}</div>}
          <button className="btn" title={theme === 'dark' ? 'Світла тема' : 'Темна тема'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
            {theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}<span className="lbl">{theme === 'dark' ? 'Світла тема' : 'Темна тема'}</span>
          </button>
        </div>
      </aside>
      <main className="main">
        {page === 'upload' && <UploadView onLoaded={d => { setDs(d); setRun(null); setRunId(null); const t = d.parts.findIndex(p => p.kind === 'table'); setPartIdx(t >= 0 ? t : 0); setPage('dataset') }} />}
        {page === 'dataset' && ds && <DatasetView ds={ds} partIdx={partIdx} setPartIdx={setPartIdx} onNext={trainable ? () => setPage('setup') : undefined} />}
        {page === 'setup' && ds && <SetupView ds={ds} partIdx={partIdx} setPartIdx={setPartIdx} onStart={id => { setRun(null); setRunId(id); setPage('pipeline') }} />}
        {page === 'pipeline' && run && <PipelineView run={run} onOpen={setPage} />}
        {page === 'graph' && run && <GraphView run={run} />}
        {page === 'layers' && run && <LayersView run={run} />}
        {page === 'results' && run && <ResultsView run={run} />}
        {page === 'candidate' && <CandidateView />}
        {page === 'data' && <DataView ds={ds} />}
        {page === 'research' && <ResearchView finished={finished} onSetup={() => setPage(ds ? 'setup' : 'upload')} />}
      </main>
    </div>
  )
}
