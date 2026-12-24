/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useMemo, useState } from 'react'
import { ChevronLeft, ChevronRight, Loader2, AlertTriangle, LogOut, Bug, Moon, Sun, Network } from 'lucide-react'
import { fmt } from '../api'
import { candOf, score, type Cand, type V9 } from './v9'
import { StepInput, StepGraph, StepModel, StepTraining, StepOutput } from './steps'
import { StepMethod } from './method'

// Майстер презентації Schema GNN v9 (підрозділ 4.1 дисертації): метод → дані → граф → модель → навчання → вихід.
// Одна вибрана пара кандидат — вакансія проходить через усі кроки.

const STEPS = ['Метод', 'Дані', 'Граф', 'Модель', 'Навчання', 'Вихід']

export default function Wizard() {
  const [m, setM] = useState<V9 | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [step, setStep] = useState(() => { try { return Number(sessionStorage.getItem('wstep6')) || 0 } catch { return 0 } })
  const [pi, setPi] = useState<number | null>(null)
  const [edit, setEdit] = useState<Cand | null>(null)
  const [theme, setTheme] = useState<string>(() => { try { return localStorage.getItem('theme') || '' } catch { return '' } })
  useEffect(() => {
    if (theme) document.documentElement.setAttribute('data-theme', theme); else document.documentElement.removeAttribute('data-theme')
    try { localStorage.setItem('theme', theme) } catch { /* сховище недоступне */ }
  }, [theme])
  useEffect(() => { try { sessionStorage.setItem('wstep6', String(step)) } catch { /* сховище недоступне */ } window.scrollTo({ top: 0 }) }, [step])
  useEffect(() => {
    fetch('data/v9.json', { cache: 'no-cache' }).then(r => { if (!r.ok) throw new Error('Не вдалося завантажити модель'); return r.json() })
      .then((d: V9) => {
        setM(d)
        const c = d.candidates.indexOf('CAND_01712'), v = d.vacancies.indexOf('VAC_0314')
        const i = d.pairs.findIndex(p => p[0] === c && p[1] === v)
        setPi(i >= 0 ? i : 0)
      }).catch(e => setErr(e.message))
  }, [])

  const pair = m && pi !== null ? m.pairs[pi] : null
  const base = useMemo(() => (m && pair ? candOf(m, pair[0]) : null), [m, pair])
  const cand = edit || base
  const res = useMemo(() => (m && pair && cand ? score(m, cand, pair[1]) : null), [m, pair, cand])

  if (err) return <div className="main"><div className="alert err"><AlertTriangle />{err}</div></div>
  if (!m || !pair || !cand || !res) return <div className="main"><div className="empty"><Loader2 className="spin" /></div></div>
  const ctx = { m, pi: pi!, pair, cand, base: base!, res, edited: !!edit, setEdit, setPi: (i: number) => { setPi(i); setEdit(null) }, go: setStep }
  return (
    <div className="wiz">
      <header className="wiz-head">
        <div className="row" style={{ gap: 10 }}><div className="brand-logo"><Network size={22} /></div>
          <div><b>Schema GNN v9</b><div className="note" style={{ fontSize: '.85rem' }}>Відповідність кандидата вакансії</div></div></div>
        <nav className="wiz-steps">
          {STEPS.map((s, i) => <button key={s} className={i === step ? 'active' : i < step ? 'done' : ''} onClick={() => setStep(i)}><span>{i + 1}</span>{s}</button>)}
        </nav>
        <div className="row" style={{ gap: 6 }}>
          <button className="btn icon" title={theme === 'dark' ? 'Світла тема' : 'Темна тема'} onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={18} /> : <Moon size={18} />}</button>
          <a className="btn icon" title="Повідомити про баг" href={`/report-bug.php?from=${encodeURIComponent(location.href)}`}><Bug size={18} /></a>
          <a className="btn icon" title="Вийти" href="logout.php"><LogOut size={18} /></a>
        </div>
      </header>
      <PairBar {...ctx} />
      <main className="wiz-body">
        {step === 0 && <StepMethod {...ctx} />}
        {step === 1 && <StepInput {...ctx} />}
        {step === 2 && <StepGraph {...ctx} />}
        {step === 3 && <StepModel {...ctx} />}
        {step === 4 && <StepTraining {...ctx} />}
        {step === 5 && <StepOutput {...ctx} />}
        <div className="row wiz-nav">
          <button className="btn" disabled={step === 0} onClick={() => setStep(step - 1)}><ChevronLeft size={18} /> {step > 0 ? STEPS[step - 1] : 'Назад'}</button>
          <span className="spacer" />
          {step < STEPS.length - 1 && <button className="btn primary" onClick={() => setStep(step + 1)}>{STEPS[step + 1]} <ChevronRight size={18} /></button>}
        </div>
      </main>
    </div>
  )
}

export type Ctx = { m: V9; pi: number; pair: [number, number, number, number, number]; cand: Cand; base: Cand; res: ReturnType<typeof score>; edited: boolean
  setEdit: (c: Cand | null) => void; setPi: (i: number) => void; go: (step: number) => void }

const SPLIT = ['навчальна', 'валідаційна', 'тестова']

function PairBar({ m, pi, pair, res, edited, setPi }: Ctx) {
  const [q, setQ] = useState('')
  const [open, setOpen] = useState(false)
  const list = useMemo(() => {
    const s = q.trim().toUpperCase()
    const out: number[] = []
    for (let i = 0; i < m.pairs.length && out.length < 40; i++) {
      const p = m.pairs[i]
      if (!s || m.candidates[p[0]].includes(s) || m.vacancies[p[1]].includes(s)) out.push(i)
    }
    return out
  }, [m, q])
  const outcome = (p: number[]) => (p[3] >= 0.5 ? (p[2] ? 'TP' : 'FP') : (p[2] ? 'FN' : 'TN'))
  return (
    <div className="pair-bar">
      <div className="row" style={{ gap: 14, flexWrap: 'wrap' }}>
        <span className="note">Пара</span>
        <b>{m.candidates[pair[0]]} і {m.vacancies[pair[1]]}</b>
        <span className="chip">{SPLIT[pair[4]]} вибірка</span>
        <span className="chip">мітка {pair[2]}</span>
        <span className={`chip ${res.p >= 0.5 ? 'green' : 'red'}`}>прогноз {fmt(res.p, 3)}{edited ? ' · змінено' : ''}</span>
        <span className="spacer" />
        <button className="btn" onClick={() => setOpen(!open)}>Інша пара</button>
      </div>
      {open && <div className="pair-pick">
        <input className="input" placeholder="CAND_… або VAC_…" value={q} onChange={e => setQ(e.target.value)} autoFocus />
        <div className="table-wrap" style={{ maxHeight: 300 }}><table className="data"><thead><tr><th>Кандидат</th><th>Вакансія</th><th>Вибірка</th><th>Мітка</th><th>Прогноз</th><th /></tr></thead>
          <tbody>{list.map(i => { const p = m.pairs[i]; return <tr key={i} className={i === pi ? 'best' : ''} style={{ cursor: 'pointer' }} onClick={() => { setPi(i); setOpen(false) }}>
            <td>{m.candidates[p[0]]}</td><td>{m.vacancies[p[1]]}</td><td>{SPLIT[p[4]]}</td><td className="num">{p[2]}</td><td className="num">{fmt(p[3], 3)}</td><td><span className="chip">{outcome(p)}</span></td></tr> })}</tbody></table></div>
      </div>}
    </div>
  )
}
