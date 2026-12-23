/* eslint-disable @typescript-eslint/no-explicit-any */
import { useDeferredValue, useEffect, useMemo, useState } from 'react'
import { Loader2, UserCheck, AlertTriangle, Sigma } from 'lucide-react'
import { fmt } from '../api'
import { useHgt, HgtExplain, HgtStatus, type HgtInput } from './HgtPanel'

// Оцінка одного кандидата навченою моделлю: пари кандидат — вакансія для кожної вакансії датасету,
// ознаки рахуються так само, як у scripts/build_jobs_dataset.py, дерева XGBoost обчислюються у браузері.

type Tree = number | [number, number, Tree, Tree, number, number]
interface Matcher {
  model: string; metrics: any; feature_names: string[]; base_margin: number; trees: Tree[]
  roles: { key: string; label: string }[]; skills: { key: string; label: string }[]; ees_cfg: any
  vacancies: { columns: string[]; rows: any[][] }
}

interface Cand {
  role: string; skills: string[]; years: string; age: string; education: string; english: string; internships: string
  projects: string; yearsAgo: string; salary: string; student: boolean; jobs: string
}
const EMPTY: Cand = { role: '', skills: [], years: '', age: '', education: '', english: '0', internships: '0', projects: '0', yearsAgo: '0', salary: '', student: false, jobs: '' }
const LEVEL = ['—', 'Junior', 'Junior', 'Middle', 'Senior', 'Lead']
const num = (s: string) => (s.trim() === '' ? NaN : Number(s.replace(',', '.')))

function walk(n: Tree, x: Float64Array): number {
  while (Array.isArray(n)) {
    const v = x[n[0]]
    n = Number.isNaN(v) ? (n[4] === 0 ? n[2] : n[3]) : (Math.fround(v) < Math.fround(n[1]) ? n[2] : n[3])
  }
  return n
}

// EES за webapp/backend/ees.py: стажування, проєкти і давність досвіду (рекомендацій і стеків у датасеті немає)
function ees(c: Cand, cfg: any) {
  const w = cfg.weights, e = cfg.endorsement
  const intern = Math.max(0, num(c.internships) || 0), proj = Math.max(0, Math.min(10, num(c.projects) || 0))
  const ago = Math.max(0, num(c.yearsAgo) || 0)
  const ci = (w.internship ?? 0.5) * 0.8 * Math.log1p(2.0) * intern
  const cp = (w.university_project ?? 0.3) * 0.5 * Math.log1p(3.5) * proj
  const base = ci + cp
  const endorse = e.base + e.multiplier * (1 - Math.exp(-e.decay_rate * 0))
  const decay = Math.exp(-cfg.time_decay_rate * ago)
  const bonus = base > 1.5 ? 1 + 0.2 / (1 + Math.exp(-5 * (base - 2.0))) : 1.0
  const value = Math.min(Math.pow(Math.max(base, 0), 0.8) * endorse * decay * bonus, 5)
  return { value, base, ci, cp, endorse, decay, bonus }
}

function score(m: Matcher, vcol: Record<string, number>, c: Cand, keep = true) {
  const fi = Object.fromEntries(m.feature_names.map((n, i) => [n, i]))
  const E = ees(c, m.ees_cfg)
  const yrs = num(c.years), yrs0 = Number.isNaN(yrs) ? 0 : yrs, sal = num(c.salary)
  const cs = Object.fromEntries(m.skills.map(s => [s.key, c.skills.includes(s.key) ? 1 : 0]))
  const cand: Record<string, number> = {
    candidate_age: num(c.age), candidate_education_level: num(c.education), candidate_is_student: c.student ? 1 : 0,
    candidate_years_experience: yrs, candidate_jobs_count: num(c.jobs), candidate_internships_count: num(c.internships) || 0,
    candidate_projects_count: Math.min(10, num(c.projects) || 0), candidate_years_ago: num(c.yearsAgo),
    candidate_salary_expected: sal, candidate_english_level: num(c.english) || 0, candidate_skills_count: c.skills.length,
  }
  for (const s of m.skills) cand[`candidate_skill_${s.key}`] = cs[s.key]
  const role = c.role || 'other'
  const out: any[] = []
  for (const row of m.vacancies.rows) {
    const v = (k: string) => { const x = row[vcol[k]]; return x === null || x === undefined ? NaN : x }
    const x = new Float64Array(m.feature_names.length).fill(NaN)
    const put = (k: string, val: number) => { if (k in fi) x[fi[k]] = val }
    let need = 0, matched = 0, union = 0
    for (const s of m.skills) {
      const a = v(`vacancy_skill_${s.key}`) || 0, b = cs[s.key]
      need += a; matched += a && b ? 1 : 0; union += a || b ? 1 : 0
    }
    const req = v('vacancy_required_experience'), smax = v('vacancy_salary_max'), vlev = v('vacancy_position_level')
    const vrole = row[vcol['vacancy_role']]
    put('pair_skills_matched', matched)
    put('pair_skill_coverage', need ? Math.round((matched / need) * 1e4) / 1e4 : NaN)
    put('pair_skill_jaccard', union ? Math.round((matched / union) * 1e4) / 1e4 : 0)
    put('pair_same_role', role === vrole ? 1 : 0)
    put('pair_experience_gap', !Number.isNaN(req) && !Number.isNaN(yrs) ? Math.round((yrs - req) * 100) / 100 : NaN)
    put('pair_experience_ok', Number.isNaN(req) ? NaN : yrs0 >= req ? 1 : 0)
    put('pair_experience_ok_ees', Number.isNaN(req) ? NaN : yrs0 + E.value >= req ? 1 : 0)
    put('pair_salary_fit', !Number.isNaN(sal) && !Number.isNaN(smax) ? (sal <= smax * 1.1 ? 1 : 0) : NaN)
    put('pair_level_gap', vlev - Math.min(4, Math.floor(yrs0 / 2) + 1))
    for (const [k, val] of Object.entries(cand)) put(k, val)
    for (const k of m.vacancies.columns) if (k.startsWith('vacancy_') && k !== 'vacancy_role' && k !== 'vacancy_source' && k !== 'vacancy_title' && k !== 'vacancy_id') put(k, v(k))
    for (const r of m.roles) { put(`candidate_role_${r.key}`, role === r.key ? 1 : 0); put(`vacancy_role_${r.key}`, vrole === r.key ? 1 : 0) }
    let margin = m.base_margin
    for (const t of m.trees) margin += walk(t, x)
    out.push({ vi: out.length, x: keep ? x : null, vid: String(row[vcol['vacancy_id']]), margin, p: 1 / (1 + Math.exp(-margin)), title: row[vcol['vacancy_title']], role: vrole, source: row[vcol['vacancy_source']],
      level: vlev, smin: v('vacancy_salary_min'), smax, req, need, matched, okEes: Number.isNaN(req) ? null : yrs0 + E.value >= req, ok: Number.isNaN(req) ? null : yrs0 >= req })
  }
  out.sort((a, b) => b.p - a.p)
  return { E, list: out, fit: out.filter(o => o.p >= 0.5).length, total: out.length, role }
}

export default function CandidateView() {
  const [m, setM] = useState<Matcher | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [c, setC] = useState<Cand>(EMPTY)
  const [onlyRole, setOnlyRole] = useState(false)
  const [selVi, setSelVi] = useState<number | null>(null)
  useEffect(() => {
    fetch('data/matcher.json', { cache: 'no-cache' }).then(r => { if (!r.ok) throw new Error('Модель для оцінки кандидата доступна в онлайн-версії'); return r.json() })
      .then(setM).catch(e => setErr(e.message))
  }, [])
  const vcol = useMemo(() => Object.fromEntries((m?.vacancies.columns || []).map((k, i) => [k, i])), [m])
  // оцінка перераховується автоматично при кожній зміні анкети; відкладене значення не гальмує введення
  const dc = useDeferredValue(c)
  const res = useMemo(() => (m && dc.role ? { ...score(m, vcol, dc), cand: dc } : null), [m, vcol, dc])
  // графова модель HGT: та сама анкета, рахується у Web Worker для кожної вакансії
  const hgtIn = useMemo<HgtInput | null>(() => (res && m ? { names: m.feature_names, role: res.role, ees: res.E.value,
    pairs: res.list.map((o: any) => ({ vi: o.vi, x: o.x, role: o.role, source: o.source, vid: o.vid })) } : null), [res, m])
  const hgt = useHgt(hgtIn)
  const [rank, setRank] = useState<'hgt' | 'xgb' | 'avg'>('hgt')
  const ranked = useMemo(() => {
    if (!res) return []
    const hp = hgt.byVi
    const list = res.list.map((o: any) => ({ ...o, ph: hp ? hp.get(o.vi) ?? NaN : NaN }))
    const key = (o: any) => (!hp || rank === 'xgb' ? o.p : rank === 'hgt' ? o.ph : (o.p + o.ph) / 2)
    return list.sort((a: any, b: any) => key(b) - key(a))
  }, [res, hgt.byVi, rank])
  const hgtFit = hgt.byVi ? [...hgt.byVi.values()].filter(v => v >= 0.5).length : null
  const sel = res ? ranked.find((o: any) => o.vi === selVi) || ranked[0] : null
  const { explain } = hgt
  useEffect(() => { if (sel && hgt.byVi) explain(sel.vi) }, [sel?.vi, hgt.byVi]) // eslint-disable-line react-hooks/exhaustive-deps
  const vacTitle = useMemo(() => {
    const t = new Map<string, string>()
    if (m) for (const row of m.vacancies.rows) t.set(String(row[vcol['vacancy_id']]), row[vcol['vacancy_title']])
    return (vid: string) => t.get(vid) || vid
  }, [m, vcol])

  if (err) return <div className="alert err"><AlertTriangle />{err}</div>
  if (!m) return <div className="empty"><Loader2 className="spin" /></div>
  const set = (k: keyof Cand, v: any) => setC(s => ({ ...s, [k]: v }))

  const roleLabel = (k: string) => m.roles.find(r => r.key === k)?.label || k
  const shown = res ? ranked.filter((o: any) => !onlyRole || o.role === res.role).slice(0, 20) : []
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Оцінка кандидата</h1>
          <p>Введіть дані одного кандидата. Навчена модель оцінить його відповідність кожній із {fmt(m.vacancies.rows.length)} вакансій датасету
            і покаже найкращі збіги. Показник EES рахується з кількості стажувань і проєктів та давності досвіду.</p>
        </div>
      </div>
      <div className="alert" style={{ marginBottom: 20 }}><AlertTriangle />
        Оцінку рахують дві навчені моделі прямо в браузері. Графова HGT: три шари уваги над графом записів, кандидатів, вакансій і значень
        {hgt.meta ? ` (на тесті AUC-ROC ${fmt(hgt.meta.metrics.auc_roc)}, F1 ${fmt(hgt.meta.metrics.f1)})` : ''}. Таблична {m.model}: дерева рішень
        (AUC-ROC {fmt(m.metrics.auc_roc)}, F1 {fmt(m.metrics.f1)}). Обидві навчені на тих самих парах кандидат — вакансія.</div>
      <HgtStatus meta={hgt.meta} err={hgt.err} prog={hgt.prog} />
      <div className="grid g2">
        <div className="card">
          <div className="card-head"><div className="row"><UserCheck color="var(--c1)" /><h2>Кандидат</h2></div></div>
          <div className="grid g2">
            <label className="field">Професійна група
              <select className="input" value={c.role} onChange={e => set('role', e.target.value)}>
                <option value="">Оберіть</option>{m.roles.map(r => <option key={r.key} value={r.key}>{r.label}</option>)}
              </select></label>
            <label className="field">Досвід роботи, років<input className="input" inputMode="decimal" value={c.years} onChange={e => set('years', e.target.value)} placeholder="напр. 2,5" /></label>
            <label className="field">Вік<input className="input" inputMode="numeric" value={c.age} onChange={e => set('age', e.target.value)} /></label>
            <label className="field">Освіта
              <select className="input" value={c.education} onChange={e => set('education', e.target.value)}>
                <option value="">Не вказано</option><option value="1">Середня, середня спеціальна</option><option value="2">Неповна вища, коледж</option><option value="3">Вища</option>
              </select></label>
            <label className="field">Англійська
              <select className="input" value={c.english} onChange={e => set('english', e.target.value)}>
                {['Не вказано', 'A1–A2', 'B1', 'B2', 'C1', 'C2'].map((l, i) => <option key={i} value={i}>{l}</option>)}
              </select></label>
            <label className="field">Очікувана зарплата, грн<input className="input" inputMode="numeric" value={c.salary} onChange={e => set('salary', e.target.value)} /></label>
            <label className="field">Стажувань<input className="input" inputMode="numeric" value={c.internships} onChange={e => set('internships', e.target.value)} /></label>
            <label className="field">Проєктів<input className="input" inputMode="numeric" value={c.projects} onChange={e => set('projects', e.target.value)} /></label>
            <label className="field">Років від останнього досвіду<span className="hint">0, якщо працює зараз</span><input className="input" inputMode="decimal" value={c.yearsAgo} onChange={e => set('yearsAgo', e.target.value)} /></label>
            <label className="field">Місць роботи<input className="input" inputMode="numeric" value={c.jobs} onChange={e => set('jobs', e.target.value)} /></label>
          </div>
          <label className="row" style={{ fontWeight: 600, marginTop: 14 }}><input type="checkbox" checked={c.student} onChange={e => set('student', e.target.checked)} style={{ width: 20, height: 20 }} /> Студент</label>
          <div className="field" style={{ marginTop: 16 }}>Навички
            <div className="row" style={{ gap: 8, marginTop: 8 }}>
              {m.skills.map(s => <button key={s.key} type="button" className={`chip ${c.skills.includes(s.key) ? 'blue' : ''}`} style={{ cursor: 'pointer' }}
                onClick={() => set('skills', c.skills.includes(s.key) ? c.skills.filter(x => x !== s.key) : [...c.skills, s.key])}>{s.label}</button>)}
            </div>
          </div>
          <div className="row" style={{ marginTop: 20 }}>
            <button className="btn" onClick={() => { setC(EMPTY); setSelVi(null) }}>Очистити</button>
            <span className="note">{c.role ? 'Оцінка оновлюється одразу після зміни будь-якого поля' : "Оцінка з'явиться після вибору професійної групи"}</span>
          </div>
        </div>
        <div>
          {!res ? <div className="card"><p className="note">Оберіть професійну групу, позначте навички і заповніть відомі поля. Оцінка рахується автоматично. Порожні поля модель вважає невідомими.</p></div> : <>
            <div className="grid g2">
              <div className="stat accent"><div className="label">Підходить до вакансій</div><div className="value">{hgtFit === null ? '…' : fmt(hgtFit)}</div>
                <div className="sub">з {fmt(res.total)} за HGT, ймовірність від 50%; за {m.model} {fmt(res.fit)}</div></div>
              <div className="stat"><div className="label">Найкращий збіг</div><div className="value">{fmt((rank === 'xgb' || !hgt.byVi ? ranked[0].p : rank === 'hgt' ? ranked[0].ph : (ranked[0].p + ranked[0].ph) / 2) * 100, 1)}%</div><div className="sub">{ranked[0].title}</div></div>
            </div>
            <div className="card mt">
              <div className="card-head"><div className="row"><Sigma color="var(--c3)" /><h2>Показник EES</h2></div><span className="chip green">{fmt(res.E.value, 3)} року</span></div>
              <p className="note" style={{ margin: '4px 0 10px' }}>Скільки років комерційного досвіду еквівалентні академічному і проєктному досвіду кандидата.</p>
              <div className="table-wrap"><table className="data"><tbody>
                <tr><td>Внесок стажувань</td><td className="num">{fmt(res.E.ci, 3)}</td></tr>
                <tr><td>Внесок проєктів</td><td className="num">{fmt(res.E.cp, 3)}</td></tr>
                <tr><td>Основа (сума внесків)</td><td className="num">{fmt(res.E.base, 3)}</td></tr>
                <tr><td>Згасання з часом</td><td className="num">{fmt(res.E.decay, 3)}</td></tr>
                <tr><td>Бонус за поріг</td><td className="num">{fmt(res.E.bonus, 3)}</td></tr>
                <tr><td><b>EES</b></td><td className="num"><b>{fmt(res.E.value, 3)}</b></td></tr>
              </tbody></table></div>
            </div>
          </>}
        </div>
      </div>
      {res && <div className="card mt">
        <div className="card-head"><div><h2>Найкращі вакансії для кандидата</h2>
          <p className="note">Ймовірність відповідності за графовою моделлю HGT і за {m.model}. «Досвід з EES» — комерційний досвід плюс EES проти потрібного у вакансії. Натисніть на рядок, щоб побачити, як саме порахована оцінка.</p></div>
          <div className="row" style={{ gap: 14 }}>
            <div className="seg" role="radiogroup" aria-label="Ранжувати за">
              {([['hgt', 'HGT'], ['xgb', m.model], ['avg', 'Середнє']] as const).map(([k, l]) => <button key={k} role="radio" aria-checked={rank === k} className={rank === k ? 'active' : ''} onClick={() => setRank(k)}>{l}</button>)}
            </div>
            <label className="row" style={{ fontWeight: 600 }}><input type="checkbox" checked={onlyRole} onChange={e => setOnlyRole(e.target.checked)} style={{ width: 20, height: 20 }} /> Лише група «{roleLabel(res.role)}»</label></div></div>
        <div className="table-wrap"><table className="data"><thead><tr><th>Вакансія</th><th>Група</th><th>Рівень</th><th>Зарплата, грн</th><th>Досвід, років</th><th>Навички</th><th>Досвід з EES</th><th style={{ minWidth: 150 }}>HGT</th><th style={{ minWidth: 150 }}>{m.model}</th></tr></thead>
          <tbody>{shown.map((o: any, i: number) => (
            <tr key={i} onClick={() => setSelVi(o.vi)} className={sel === o ? 'best' : ''} style={{ cursor: 'pointer' }}>
              <td style={{ whiteSpace: 'normal', minWidth: 220 }}>{o.title}<div className="note" style={{ fontSize: '.85rem' }}>{o.source}</div></td>
              <td style={{ whiteSpace: 'normal' }}>{roleLabel(o.role)}</td><td>{LEVEL[o.level] || '—'}</td>
              <td className="num">{Number.isNaN(o.smax) ? '—' : Number.isNaN(o.smin) ? `до ${fmt(Math.round(o.smax))}` : `${fmt(Math.round(o.smin))} – ${fmt(Math.round(o.smax))}`}</td>
              <td className="num">{Number.isNaN(o.req) ? '—' : fmt(o.req, 1)}</td>
              <td className="num">{o.need ? `${o.matched} з ${o.need}` : '—'}</td>
              <td>{o.okEes === null ? '—' : o.okEes ? <span className="chip green">{o.ok ? 'достатньо' : 'достатньо з EES'}</span> : <span className="chip red">замало</span>}</td>
              <td><Prob v={o.ph} /></td><td><Prob v={o.p} /></td>
            </tr>))}</tbody></table></div>
      </div>}
      <Batch m={m} vcol={vcol} roleLabel={roleLabel} onOpen={cc => { setC(cc); setSelVi(null); window.scrollTo({ top: 0, behavior: 'smooth' }) }} />
      {res && sel && hgt.meta && hgt.byVi && <HgtExplain meta={hgt.meta} one={hgt.one && hgt.one.vi === sel.vi ? hgt.one : null} title={sel.title} vacTitle={vacTitle} roleLabel={roleLabel} />}
      {res && sel && <Explain m={m} o={sel} E={res.E} cand={res.cand} roleLabel={roleLabel} />}
    </>
  )
}

function Prob({ v }: { v: number }) {
  if (Number.isNaN(v)) return <span className="note">…</span>
  return <div className="row" style={{ gap: 8, flexWrap: 'nowrap' }}><div className="bar" style={{ flex: 1, minWidth: 60 }}><i style={{ width: `${v * 100}%`, background: v >= 0.5 ? 'var(--c3)' : 'var(--c2)' }} /></div><b>{fmt(v * 100, 1)}%</b></div>
}

// ───────── пояснення оцінки ─────────

// Внески ознак уздовж шляху в кожному дереві: зміна середнього значення піддерева на кожному кроці
// приписується ознаці вузла. Базове значення (середнє по навчальних парах) + сума внесків = відповідь моделі.
function contributions(m: Matcher, x: Float64Array) {
  const acc = new Float64Array(m.feature_names.length)
  let expected = m.base_margin
  for (let t of m.trees) {
    if (!Array.isArray(t)) { expected += t; continue }
    expected += t[5]
    while (Array.isArray(t)) {
      const node: [number, number, Tree, Tree, number, number] = t
      const v: number = x[node[0]]
      const nxt: Tree = Number.isNaN(v) ? (node[4] === 0 ? node[2] : node[3]) : (Math.fround(v) < Math.fround(node[1]) ? node[2] : node[3])
      acc[node[0]] += (Array.isArray(nxt) ? nxt[5] : nxt) - node[5]
      t = nxt
    }
  }
  return { expected, acc }
}

const PAIR: Record<string, [string, string]> = {
  pair_skills_matched: ['Збіг навичок', 'кількість навичок, які є і у вакансії, і в кандидата'],
  pair_skill_coverage: ['Покриття вимог', 'збіг навичок ÷ кількість навичок, потрібних у вакансії'],
  pair_skill_jaccard: ['Подібність навичок', 'збіг ÷ кількість навичок, які є хоча б в одного (коефіцієнт Жаккара)'],
  pair_same_role: ['Та сама професійна група', '1, якщо група кандидата збігається з групою вакансії'],
  pair_experience_gap: ['Розрив досвіду, років', 'досвід кандидата − досвід, потрібний у вакансії'],
  pair_experience_ok: ['Досвіду достатньо', '1, якщо досвід кандидата ≥ потрібного'],
  pair_experience_ok_ees: ['Досвіду достатньо з EES', '1, якщо досвід кандидата + EES ≥ потрібного'],
  pair_salary_fit: ['Зарплата вкладається', '1, якщо очікувана зарплата ≤ максимум вакансії × 1,1'],
  pair_level_gap: ['Розрив рівня', 'рівень вакансії − рівень кандидата за досвідом (до 2 років — 1, 2–4 — 2 …)'],
}
const SIDE: Record<string, string> = {
  age: 'вік', education_level: 'освіта', is_student: 'студент', years_experience: 'досвід, років', jobs_count: 'місць роботи',
  internships_count: 'стажувань', projects_count: 'проєктів', years_ago: 'років від останнього досвіду', salary_expected: 'очікувана зарплата',
  english_level: 'англійська', skills_count: 'кількість навичок', position_level: 'рівень посади', salary_min: 'зарплата від',
  salary_max: 'зарплата до', required_experience: 'потрібний досвід', remote_allowed: 'віддалено',
}

function label(name: string, m: Matcher, roleLabel: (k: string) => string): [string, string] {
  if (PAIR[name]) return [PAIR[name][0], 'пара']
  for (const side of ['candidate', 'vacancy'] as const) {
    const who = side === 'candidate' ? 'Кандидат' : 'Вакансія'
    const p = `${side}_`
    if (!name.startsWith(p)) continue
    const rest = name.slice(p.length)
    if (rest.startsWith('skill_')) { const k = rest.slice(6); return [`${who}: навичка «${m.skills.find(s => s.key === k)?.label || k}»`, side] }
    if (rest.startsWith('role_')) return [`${who}: група «${roleLabel(rest.slice(5))}»`, side]
    return [`${who}: ${SIDE[rest] || rest}`, side]
  }
  return [name, '']
}

const sig = (z: number) => 1 / (1 + Math.exp(-z))
const val = (v: number) => (Number.isNaN(v) ? 'невідомо' : fmt(Math.round(v * 1000) / 1000))

function Explain({ m, o, E, cand, roleLabel }: { m: Matcher; o: any; E: any; cand: Cand; roleLabel: (k: string) => string }) {
  const { expected, acc } = useMemo(() => contributions(m, o.x), [m, o])
  const items = m.feature_names.map((n, i) => ({ n, i, c: acc[i], v: o.x[i] })).filter(r => Math.abs(r.c) > 1e-6).sort((a, b) => Math.abs(b.c) - Math.abs(a.c))
  const top = items.slice(0, 14)
  const maxAbs = Math.max(1e-6, ...top.map(t => Math.abs(t.c)))
  const up = items.filter(t => t.c > 0).reduce((s, t) => s + t.c, 0), down = items.filter(t => t.c < 0).reduce((s, t) => s + t.c, 0)
  const cfg = m.ees_cfg
  const fi = (n: string) => m.feature_names.indexOf(n)
  return (
    <>
      <div className="card mt">
        <h2>Як порахувала {m.model}: {o.title}</h2>
        <p className="note" style={{ margin: '4px 0 14px' }}>Вакансія з {o.source}, група «{roleLabel(o.role)}». Модель {m.model}: {m.trees.length} дерев рішень,
          кожне дерево за значеннями ознак пари дає число, їх сума плюс початкове значення — це логарифм шансів, з якого виходить ймовірність.</p>
        <div className="grid g4">
          <div className="stat"><div className="label">Початкова оцінка</div><div className="value">{fmt(sig(expected) * 100, 1)}%</div><div className="sub">середня по навчальних парах</div></div>
          <div className="stat"><div className="label">Підвищують</div><div className="value" style={{ color: 'var(--c3)' }}>+{fmt(up, 2)}</div><div className="sub">сума внесків, лог-шанси</div></div>
          <div className="stat"><div className="label">Знижують</div><div className="value" style={{ color: 'var(--c2)' }}>{fmt(down, 2)}</div><div className="sub">сума внесків, лог-шанси</div></div>
          <div className="stat accent"><div className="label">Підсумок</div><div className="value">{fmt(o.p * 100, 1)}%</div><div className="sub">{fmt(expected, 2)} {up + down >= 0 ? '+' : '−'} {fmt(Math.abs(up + down), 2)} = {fmt(o.margin, 2)}</div></div>
        </div>
        <h3 style={{ margin: '20px 0 10px' }}>Що найбільше вплинуло</h3>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          {top.map(t => {
            const [lab, side] = label(t.n, m, roleLabel)
            return (
              <div key={t.n} style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1.4fr) 110px minmax(0, 1fr) 70px', gap: 12, alignItems: 'center' }}>
                <span style={{ overflowWrap: 'anywhere' }}>{lab}{side === 'pair' && <span className="note" style={{ fontSize: '.85rem' }}> · ознака пари</span>}</span>
                <span className="note" style={{ textAlign: 'right' }}>{val(t.v)}</span>
                <div style={{ display: 'flex', height: 14 }}>
                  <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>{t.c < 0 && <i style={{ width: `${(100 * -t.c) / maxAbs}%`, background: 'var(--c2)', borderRadius: '6px 0 0 6px' }} />}</div>
                  <div style={{ width: 2, background: 'var(--border)' }} />
                  <div style={{ flex: 1 }}>{t.c > 0 && <i style={{ display: 'block', height: '100%', width: `${(100 * t.c) / maxAbs}%`, background: 'var(--c3)', borderRadius: '0 6px 6px 0' }} />}</div>
                </div>
                <b style={{ textAlign: 'right', color: t.c > 0 ? 'var(--c3)' : 'var(--c2)' }}>{t.c > 0 ? '+' : '−'}{fmt(Math.abs(t.c), 3)}</b>
              </div>
            )
          })}
        </div>
        <p className="note" style={{ marginTop: 12 }}>Внесок — на скільки ознака зсуває лог-шанси на шляху через дерева: ліворуч знижує відповідність, праворуч підвищує.
          Показано {top.length} найсильніших з {items.length}.</p>
      </div>
      <div className="grid g2 mt">
        <div className="card">
          <h2>Ознаки пари кандидат — вакансія</h2>
          <p className="note" style={{ margin: '4px 0 12px' }}>Рахуються з анкети кандидата і полів вакансії так само, як для навчальних пар.</p>
          <div className="table-wrap"><table className="data"><thead><tr><th>Ознака</th><th>Значення</th><th>Як рахується</th></tr></thead>
            <tbody>{Object.entries(PAIR).filter(([k]) => fi(k) >= 0).map(([k, [lab, how]]) => <tr key={k}><td>{lab}</td><td className="num">{val(o.x[fi(k)])}</td><td className="note">{how}</td></tr>)}</tbody></table></div>
        </div>
        <div className="card">
          <h2>Звідки дані</h2>
          <div className="table-wrap mt"><table className="data"><tbody>
            <tr><td>Кандидат</td><td>анкета на цій сторінці: група «{roleLabel(cand.role)}», досвід {cand.years || 'невідомо'} р., навичок {cand.skills.length}</td></tr>
            <tr><td>Вакансія</td><td>{o.source}: рівень, зарплата, потрібний досвід, англійська і навички виділені з тексту оголошення</td></tr>
            <tr><td>Модель</td><td>{m.model}, навчена на {fmt(m.metrics.train_pairs)} парах датасету, перевірена на {fmt(m.metrics.test_pairs)} (AUC-ROC {fmt(m.metrics.auc_roc)})</td></tr>
            <tr><td>Мітка навчання</td><td>пара вважалась відповідною, якщо повні тексти резюме і вакансії найбільш схожі (35% найближчих пар)</td></tr>
          </tbody></table></div>
          <h3 style={{ margin: '18px 0 8px' }}>Розрахунок EES = {fmt(E.value, 3)}</h3>
          <p className="note">EES = (основа)<sup>0,8</sup> × рекомендації × згасання × бонус, не більше 5.</p>
          <div className="table-wrap mt"><table className="data"><tbody>
            <tr><td>Стажування</td><td className="note">{cfg.weights.internship} × 0,8 × ln(1 + 2 міс.) × {cand.internships || 0}</td><td className="num">{fmt(E.ci, 3)}</td></tr>
            <tr><td>Проєкти</td><td className="note">{cfg.weights.university_project} × 0,5 × ln(1 + 3,5 міс.) × {cand.projects || 0}</td><td className="num">{fmt(E.cp, 3)}</td></tr>
            <tr><td>Рекомендації</td><td className="note">{cfg.endorsement.base} (у датасеті немає рекомендацій)</td><td className="num">{fmt(E.endorse, 3)}</td></tr>
            <tr><td>Згасання</td><td className="note">exp(−{cfg.time_decay_rate} × {cand.yearsAgo || 0} р.)</td><td className="num">{fmt(E.decay, 3)}</td></tr>
            <tr><td>Бонус</td><td className="note">1 + 0,2 ÷ (1 + e<sup>−5(основа − 2)</sup>), якщо основа &gt; 1,5</td><td className="num">{fmt(E.bonus, 3)}</td></tr>
          </tbody></table></div>
          <p className="note" style={{ marginTop: 8 }}>Параметри з configs/config.yaml, формула з utils/helpers.py проєкту.</p>
        </div>
      </div>
    </>
  )
}

// ───────── оцінка набору кандидатів з файлу ─────────

function parseCsv(text: string): string[][] {
  const t = text.replace(/^\uFEFF/, '')
  const first = t.split(/\r?\n/, 1)[0] || ''
  const sep = [';', '\t', ','].sort((a, b) => first.split(b).length - first.split(a).length)[0]
  const rows: string[][] = []
  let row: string[] = [], cell = '', q = false
  for (let i = 0; i < t.length; i++) {
    const ch = t[i]
    if (q) { if (ch === '"') { if (t[i + 1] === '"') { cell += '"'; i++ } else q = false } else cell += ch; continue }
    if (ch === '"') q = true
    else if (ch === sep) { row.push(cell); cell = '' }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && t[i + 1] === '\n') i++; row.push(cell); rows.push(row); row = []; cell = '' }
    else cell += ch
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row) }
  return rows.filter(r => r.some(x => x.trim() !== ''))
}

// назви стовпців, які розпізнаються (без урахування регістру)
const COLS: Record<keyof Cand | 'id', string[]> = {
  id: ['id', 'кандидат', 'candidate', 'candidate_id', "ім'я", 'імя', 'name', 'піб'],
  role: ['група', 'професійна група', 'role', 'candidate_role', 'посада', 'title', 'спеціальність'],
  skills: ['навички', 'skills'], years: ['досвід', 'досвід, років', 'years', 'experience', 'candidate_years_experience'],
  age: ['вік', 'age', 'candidate_age'], education: ['освіта', 'education', 'candidate_education_level'],
  english: ['англійська', 'english', 'candidate_english_level'], internships: ['стажування', 'стажувань', 'internships', 'candidate_internships_count'],
  projects: ['проєкти', 'проєктів', 'проекти', 'projects', 'candidate_projects_count'], yearsAgo: ['років від останнього досвіду', 'years_ago', 'candidate_years_ago'],
  salary: ['зарплата', 'очікувана зарплата', 'salary', 'candidate_salary_expected'], student: ['студент', 'student', 'candidate_is_student'],
  jobs: ['місць роботи', 'jobs', 'candidate_jobs_count'],
}
const TEMPLATE = 'id;група;навички;досвід;вік;освіта;англійська;стажування;проєкти;років від останнього досвіду;зарплата;студент;місць роботи\n' +
  'К-001;Розробка (бекенд, загальна);Python, SQL, Docker, Git;2;24;вища;B2;1;3;0;45000;ні;2\n' +
  'К-002;Продажі й торгівля;Продажі, Робота з клієнтами, Excel;5;31;вища;B1;0;0;0;30000;ні;3\n' +
  'К-003;Бухгалтерія й фінанси;Бухоблік, 1С, Excel;0;21;неповна вища;A2;2;1;0;18000;так;0\n'

function toCand(rec: Record<string, string>, m: Matcher): Cand {
  const low = (s: string) => s.trim().toLowerCase()
  const r = low(rec.role || '')
  const role = m.roles.find(x => low(x.key) === r || low(x.label) === r)?.key ||
    m.roles.find(x => r && (low(x.label).includes(r) || r.includes(low(x.label).split(' ')[0])))?.key || 'other'
  const skills = (rec.skills || '').split(/[;,|]/).map(low).filter(Boolean)
    .map(s => m.skills.find(x => low(x.key) === s || low(x.label) === s || low(x.label).split(/[ ,/]+/).includes(s))?.key).filter(Boolean) as string[]
  const e = low(rec.education || '')
  const education = /^\d$/.test(e) ? e : e.includes('неповна') || e.includes('коледж') ? '2' : e.includes('вища') ? '3' : e.includes('серед') ? '1' : ''
  const g = low(rec.english || '')
  const english = /^\d$/.test(g) ? g : g.startsWith('c2') ? '5' : g.startsWith('c1') ? '4' : g.startsWith('b2') ? '3' : g.startsWith('b1') ? '2' : g.startsWith('a') ? '1' : '0'
  const st = low(rec.student || '')
  return { role, skills: [...new Set(skills)], years: rec.years || '', age: rec.age || '', education, english, internships: rec.internships || '0',
    projects: rec.projects || '0', yearsAgo: rec.yearsAgo || '0', salary: (rec.salary || '').replace(/\s/g, ''), student: ['так', 'yes', '1', 'true'].includes(st), jobs: rec.jobs || '' }
}

function download(name: string, text: string) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob(['\uFEFF' + text], { type: 'text/csv;charset=utf-8' }))
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

function Batch({ m, vcol, roleLabel, onOpen }: { m: Matcher; vcol: Record<string, number>; roleLabel: (k: string) => string; onOpen: (c: Cand) => void }) {
  const [rows, setRows] = useState<any[] | null>(null)
  const [prog, setProg] = useState<number | null>(null)
  const [msg, setMsg] = useState<string | null>(null)
  const run = async (file: File) => {
    setMsg(null); setRows(null)
    const table = parseCsv(await file.text())
    if (table.length < 2) { setMsg('У файлі немає рядків з кандидатами'); return }
    const head = table[0].map(h => h.trim().toLowerCase())
    const idx: Record<string, number> = {}
    for (const [k, names] of Object.entries(COLS)) { const i = head.findIndex(h => names.includes(h)); if (i >= 0) idx[k] = i }
    if (idx.role === undefined && idx.skills === undefined) { setMsg('Не знайдено стовпців «група» або «навички». Скористайтеся шаблоном.'); return }
    const data = table.slice(1, 2001)
    const out: any[] = []
    setProg(0)
    for (let i = 0; i < data.length; i++) {
      const rec = Object.fromEntries(Object.entries(idx).map(([k, j]) => [k, data[i][j] ?? '']))
      const c = toCand(rec, m)
      const r = score(m, vcol, c, false)
      out.push({ id: rec.id || `№${i + 1}`, c, ees: r.E.value, fit: r.fit, best: r.list[0], top: r.list.slice(0, 3) })
      if (i % 10 === 9) { setProg((i + 1) / data.length); await new Promise(res => setTimeout(res, 0)) }
    }
    setProg(null); setRows(out)
    if (table.length > 2001) setMsg(`Оцінено перші 2 000 кандидатів з ${table.length - 1}`)
  }
  const exportCsv = () => {
    const q = (s: any) => `"${String(s ?? '').replace(/"/g, '""')}"`
    const lines = ['кандидат;група;EES;вакансій з відповідністю від 50%;найкраща вакансія;відповідність, %;2-га вакансія;%;3-тя вакансія;%']
    for (const r of rows || []) lines.push([q(r.id), q(roleLabel(r.c.role)), r.ees.toFixed(3).replace('.', ','), r.fit,
      ...r.top.flatMap((t: any) => [q(t.title), (t.p * 100).toFixed(1).replace('.', ',')])].join(';'))
    download('ocinka-kandydativ.csv', lines.join('\n'))
  }
  return (
    <div className="card mt">
      <div className="card-head"><div><h2>Оцінка набору кандидатів з файлу</h2>
        <p className="note">CSV з кандидатами в рядках. Для кожного кандидата модель XGBoost рахує EES і відповідність кожній вакансії датасету (графова HGT для тисяч кандидатів у браузері рахувала б надто довго, її оцінка — у формі вище).
          Стовпці розпізнаються за назвами: група, навички (через кому), досвід, вік, освіта, англійська, стажування, проєкти, зарплата, студент.</p></div>
        <div className="row">
          <button className="btn" onClick={() => download('shablon-kandydativ.csv', TEMPLATE)}>Шаблон CSV</button>
          <label className="btn primary" style={{ cursor: 'pointer' }}>Завантажити файл<input type="file" accept=".csv,.tsv,.txt" hidden onChange={e => { const f = e.target.files?.[0]; if (f) run(f); e.target.value = '' }} /></label>
        </div></div>
      {prog !== null && <div><div className="note">Оцінено {Math.round(prog * 100)}%</div><div className="progress mt" style={{ marginTop: 6 }}><i style={{ width: `${Math.max(3, prog * 100)}%` }} /></div></div>}
      {msg && <div className="alert" style={{ marginTop: 12 }}><AlertTriangle />{msg}</div>}
      {rows && <>
        <div className="row" style={{ margin: '12px 0' }}><span className="chip blue">кандидатів {fmt(rows.length)}</span>
          <span className="chip green">з хоча б однією вакансією від 50%: {fmt(rows.filter(r => r.fit > 0).length)}</span>
          <button className="btn" onClick={exportCsv}>Вивантажити результат CSV</button></div>
        <div className="table-wrap" style={{ maxHeight: 520 }}><table className="data"><thead><tr><th>Кандидат</th><th>Група</th><th>EES</th><th>Вакансій від 50%</th><th>Найкраща вакансія</th><th>Відповідність</th></tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i} onClick={() => onOpen(r.c)} style={{ cursor: 'pointer' }}>
            <td>{r.id}</td><td style={{ whiteSpace: 'normal' }}>{roleLabel(r.c.role)}</td><td className="num">{fmt(r.ees, 3)}</td><td className="num">{fmt(r.fit)}</td>
            <td style={{ whiteSpace: 'normal', minWidth: 220 }}>{r.best.title}</td><td className="num"><b>{fmt(r.best.p * 100, 1)}%</b></td></tr>)}</tbody></table></div>
        <p className="note" style={{ marginTop: 8 }}>Натисніть на рядок, щоб відкрити кандидата у формі вище з поясненням оцінки.</p>
      </>}
    </div>
  )
}
