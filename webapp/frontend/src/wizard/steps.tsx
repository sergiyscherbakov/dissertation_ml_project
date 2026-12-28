/* eslint-disable @typescript-eslint/no-explicit-any */
import { useMemo, useState } from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts'
import { fmt } from '../api'
import { COLUMNS, ROLE, NODE_UA, NODE_INFO, NODE_FEATS, DISSERTATION, SKILL_TO_CAT, CAT_PARENT, CAT_ROOTS, SPEC_COVERS, PERSON_GROUPS, VECTOR_TYPES, type Role } from './columns'
import { eesOf, nodeName, nodeType, relName, score, zPerson, zVacancy, type Cand } from './v9'
import type { Ctx } from './Wizard'
import { LabelRuleCard, TrainingProcedure } from './method'

const ROLE_CHIP: Record<Role, string> = { key: '', person: 'blue', vacancy: 'orange', edge: 'purple', label: 'green' }
const TYPE_COLOR: Record<string, string> = {
  person: 'var(--c1)', vacancy: 'var(--c2)', skill: 'var(--c4)', skill_category: 'var(--c5)', org: 'var(--c6)',
  language: 'var(--c3)', country: 'var(--c3)', specialty: 'var(--c5)', job_position: 'var(--c6)', product: 'var(--c4)',
}
// зворотні ребра (у них сусід → вузол) підписано назвою прямого зв'язку, як у таблиці типів ребер
const FWD: Record<string, string> = {
  rev_has_skill: 'has_skill', rev_worked: 'worked_at', spoken_by: 'speaks', has_citizen: 'from_country', enrolled: 'studied',
  targeted_by: 'targets_position', has_contributor: 'contributes_to', rev_req_skill: 'requires_skill', rev_posted: 'posted_by', position_in: 'has_position',
}
const fwd = (r: string) => FWD[r] || r
const n2 = (v: number, d = 2) => fmt(Math.round(v * 10 ** d) / 10 ** d)
const fx = (v: number, d: number) => v.toFixed(d).replace('.', ',')

export function Head({ n, title, sub }: { n: number; title: string; sub: string }) {
  return <div className="wiz-title"><span>{n}</span><div><h1>{title}</h1><p>{sub}</p></div></div>
}

// ═════════════════════ 1. Вхід ═════════════════════

function cellValue(c: Ctx, name: string): string {
  const { m, pair, cand } = c
  const vi = pair[1]
  if (name === 'candidate_id') return m.candidates[pair[0]]
  if (name === 'vacancy_id') return m.vacancies[vi]
  if (name === 'match_label') return String(pair[2])
  if (name === 'match_score') return n2(m.match_score[c.pi], 3)
  const pc = m.person_cols.indexOf(name)
  if (pc >= 0) return name === 'candidate_years_experience' ? `${n2(cand.raw[pc], 3)} (${Math.round(cand.raw[pc] * 12)} міс.)` : n2(cand.raw[pc], 3)
  const vc = m.vacancy_cols.indexOf(name)
  if (vc >= 0) return n2(m.vacancy_raw[vi][vc], 3)
  if (name.startsWith('candidate_skill_')) return String(cand.skills[m.cand_skill_cols.indexOf(name.slice(16))])
  if (name.startsWith('vacancy_skill_')) return String(m.vacancy_skills[vi][m.vac_skill_cols.indexOf(name.slice(14))])
  return '—'
}

export function StepInput(c: Ctx) {
  const { m } = c
  const [filter, setFilter] = useState<'all' | Role>('all')
  const rows = COLUMNS.filter(x => filter === 'all' || x.role === filter)
  const s = m.split ?? { train: 7000, val: 1500, test: 1500, pos_share: 0.525 }
  return (
    <>
      <Head n={2} title="Дані" sub="Синтетичний датасет за схемою бази даних skillsdb_20 (освіта, навички, досвід, записи блокчейн-системи TEBI): пари кандидата і вакансії з міткою відповідності." />
      <div className="grid g4">
        <div className="stat"><div className="label">train.csv</div><div className="value">{fmt(s.train)}</div><div className="sub">пар × 42 стовпці</div></div>
        <div className="stat"><div className="label">validation.csv</div><div className="value">{fmt(s.val)}</div><div className="sub">пар × 42 стовпці</div></div>
        <div className="stat"><div className="label">test.csv</div><div className="value">{fmt(s.test)}</div><div className="sub">пар × 42 стовпці</div></div>
        <div className="stat"><div className="label">person_rich_features.csv</div><div className="value">{fmt(m.candidates.length)}</div><div className="sub">кандидатів × 17 стовпців</div></div>
      </div>
      <p className="note mt">Частка пар з міткою 1: {fmt(s.pos_share * 100, 1)}%. Префікс назви стовпця вказує вузол графу, якому належить значення:
        candidate_ відповідає person, vacancy_ відповідає vacancy, стовпці *_skill_* стають ребрами до вузлів skill, стовпці *_id стають ключами вузлів.</p>
      <div className="card mt">
        <div className="card-head"><h2>Стовпці і їх роль у графі</h2>
          <div className="seg">{(['all', 'key', 'person', 'vacancy', 'edge', 'label'] as const).map(k =>
            <button key={k} className={filter === k ? 'active' : ''} onClick={() => setFilter(k)}>{k === 'all' ? 'Усі' : ROLE[k]}</button>)}</div></div>
        <div className="table-wrap" style={{ maxHeight: 560 }}><table className="data"><thead><tr><th>Стовпець</th><th>Зміст</th><th>Роль</th><th>У графі</th><th>Значення пари</th></tr></thead>
          <tbody>{rows.map(x => <tr key={x.name}><td><code>{x.name}</code>{x.file === 'rich' && <div className="note" style={{ fontSize: '.8rem' }}>person_rich_features</div>}</td>
            <td style={{ whiteSpace: 'normal', minWidth: 200 }}>{x.ua}</td><td><span className={`chip ${ROLE_CHIP[x.role]}`}>{ROLE[x.role]}</span></td>
            <td style={{ whiteSpace: 'normal', minWidth: 220 }} className="note">{x.how}</td><td className="num">{cellValue(c, x.name)}</td></tr>)}</tbody></table></div>
      </div>
      <LabelRuleCard {...c} />
      <EesCard m={m} cand={c.cand} title={`Метрика EES кандидата ${m.candidates[c.pair[0]]}`} />
    </>
  )
}

// Розрахунок candidate_ees_score вибраного кандидата із записів candidate_experience.csv (utils/helpers.calculate_ees)
const EXP_UA = ['стажування', 'проєкт']
export function EesCard({ m, cand, title = 'Метрика EES' }: { m: Ctx['m']; cand: Cand; title?: string }) {
  const g = (n: string) => cand.raw[m.person_cols.indexOf(n)]
  const skills = m.cand_skill_cols.filter((_, i) => cand.skills[i] > 0)
  const E = eesOf(cand.exp, g('candidate_endorsements_count'), skills)
  return (
    <div className="card mt">
      <h2>{title}</h2>
      <p className="mt"><b>Сутність метрики.</b> EES (Experience Equivalence Score) переводить навчальний досвід, стажування і проєкти випускника в еквівалент стажу роботи в роках, щоб порівняти кандидата з вимогою вакансії. Метрика обчислюється до побудови графа, і її значення стає однією з 32 ознак вузла person.</p>
      <div className="formula mt">EES = base<sup>0,8</sup> × endorsement × synergy × time_decay × threshold_bonus, не більше 5</div>
      <div className="grid mt" style={{ gridTemplateColumns: 'minmax(0, 1fr)' }}>
        <div className="table-wrap"><table className="data"><tbody>
          <tr><td>base</td><td className="note">Базовий досвід. Зростає логарифмічно, тому перші місяці стажування мають найбільшу вагу. Σ вага × інтенсивність × ln(1 + тривалість, міс.), стажування 0,5 × 0,8, проєкт 0,3 × 0,5</td></tr>
          <tr><td>endorsement</td><td className="note">Підтвердження навичок роботодавцями і менторами, кожне наступне додає менше. 1 + 0,5 × (1 − e<sup>−0,3 × рекомендацій</sup>)</td></tr>
          <tr><td>synergy</td><td className="note">Бонус за поєднання навичок одного технологічного стеку. × 1,3 стек Python, Django, PostgreSQL; × 1,4 стек Python, TensorFlow або PyTorch, Machine Learning; × 1,5 стек Solidity, Web3, Blockchain</td></tr>
          <tr><td>time_decay</td><td className="note">Цінність давнього досвіду поступово згасає. e<sup>−0,15 × давність найновішого досвіду, років</sup></td></tr>
          <tr><td>threshold_bonus</td><td className="note">Сигмоїдний бонус біля порогу base = 2. 1 + 0,2 / (1 + e<sup>−5(base − 2)</sup>), якщо base &gt; 1,5, інакше 1</td></tr>
        </tbody></table></div>
        <div className="table-wrap"><table className="data"><thead><tr><th>Запис досвіду</th><th>Тривалість, міс.</th><th>Давність, міс.</th><th>Внесок у base</th></tr></thead><tbody>
          {E.parts.length ? E.parts.map((p, k) => <tr key={k}><td>{EXP_UA[p.t]}</td><td className="num">{p.d}</td><td className="num">{n2(p.ago * 12, 1)}</td><td className="num">{n2(p.v, 4)}</td></tr>)
            : <tr><td colSpan={4} className="note">записів досвіду немає</td></tr>}
          <tr><td colSpan={3}>base</td><td className="num">{n2(E.base, 4)}</td></tr>
          <tr><td colSpan={3}>base<sup>0,8</sup></td><td className="num">{n2(Math.max(E.base, 0) ** 0.8, 4)}</td></tr>
          <tr><td colSpan={3}>endorsement, рекомендацій {g('candidate_endorsements_count')}</td><td className="num">{n2(E.endorse, 4)}</td></tr>
          <tr><td colSpan={3}>synergy</td><td className="num">{n2(E.synergy, 4)}</td></tr>
          <tr><td colSpan={3}>time_decay, давність {n2(E.recent * 12, 1)} міс.</td><td className="num">{n2(E.decay, 4)}</td></tr>
          <tr><td colSpan={3}>threshold_bonus</td><td className="num">{n2(E.bonus, 4)}</td></tr>
          <tr><td colSpan={3}><b>EES</b></td><td className="num"><b>{n2(E.value, 4)}</b></td></tr>
        </tbody></table></div>
      </div>
      <p className="note mt">Записи досвіду взято з файлу candidate_experience.csv, у стовпці candidate_ees_score значення {n2(g('candidate_ees_score'), 4)}.</p>
    </div>
  )
}

// ═════════════════════ 2. Граф ═════════════════════

const POS: Record<string, [number, number]> = {
  skill_category: [450, 60], specialty: [200, 160], skill: [450, 200], person: [130, 310], org: [450, 330], vacancy: [770, 310],
  language: [110, 480], product: [300, 480], country: [600, 480], job_position: [770, 480],
}

// точка на межі плашки вузла (144 × 48) на лінії від центру (x, y) до (tx, ty), щоб стрілку було видно
function edgeEnd(x: number, y: number, tx: number, ty: number): [number, number] {
  const dx = tx - x, dy = ty - y, k = Math.min(dx ? 74 / Math.abs(dx) : Infinity, dy ? 26 / Math.abs(dy) : Infinity)
  return [x + dx * k, y + dy * k]
}

// положення підпису ребра вздовж лінії, щоб підписи не накладались
const LT: Record<string, number> = { targets_position: 0.85, contributes_to: 0.65, from_country: 0.72, studied: 0.5, has_skill: 0.42, accredits: 0.72 }

// як будується кожен тип прямих ребер (scripts/train_gat_hetero_v9.py, build_hetero_graph_v9)
const EDGE_RULE: Record<string, [string, string]> = {
  has_skill: ['rev_has_skill', 'для кожної навички з рівнем > 0 у стовпцях candidate_skill_*'],
  requires_skill: ['rev_req_skill', 'для кожної навички зі значенням 1 у стовпцях vacancy_skill_*'],
  in_category: ['has_skill_type', 'кожна навичка до своєї категорії (skill.CategoryID)'],
  parent_of: ['немає', 'ієрархія категорій, батьківська категорія до дочірньої'],
  posted_by: ['rev_posted', 'вакансія до організації з її типом і розміром компанії'],
  worked_at: ['rev_worked', 'кандидат до організацій вакансій усіх його пар'],
  speaks: ['spoken_by', 'Ukrainian для кожного кандидата, English якщо candidate_english_level > 0'],
  based_in: ['hosts_org', 'організація до країн за типом компанії'],
  from_country: ['has_citizen', 'кожен кандидат до UA'],
  studied: ['enrolled', 'за candidate_education_level, а також до 121 за записом у блокчейні'],
  accredits: ['accredited_by', 'організація до спеціальностей за типом компанії'],
  covers: ['covered_by', 'спеціальність до категорій навичок, які вона покриває'],
  has_position: ['position_in', 'вакансія до посади за vacancy_position_level (1 Junior, 2 Middle, 3 Senior)'],
  targets_position: ['targeted_by', 'кандидат до посади за досвідом (до 2, 5, 9 років і більше)'],
  contributes_to: ['has_contributor', 'проєкти > 0 до Software, запис у блокчейні до Educational'],
  produces: ['produced_by', 'організація до продукту за типом компанії'],
}

type Sel = { k: 'node' | 'edge'; id: string } | null

export function StepGraph(c: Ctx) {
  const { m } = c
  const sch = m.schema
  const fwd = sch.edges.filter(e => !e.reverse)
  const [pin, setPin] = useState<Sel>({ k: 'node', id: 'skill_category' })
  const [hov, setHov] = useState<Sel>(null)
  const sel = hov || pin
  const onEdge = (e: { src: string; dst: string; rel: string }) => sel?.k === 'edge' ? sel.id === e.rel : sel?.k === 'node' && (e.src === sel.id || e.dst === sel.id)
  const onNode = (t: string) => sel?.k === 'node' ? sel.id === t : sel?.k === 'edge' && fwd.some(e => e.rel === sel.id && (e.src === t || e.dst === t))
  return (
    <>
      <Head n={3} title="Гетерогенний граф" sub="Один граф для всіх кандидатів і вакансій. Тестові пари входять у граф без міток." />
      <div className="card">
        <h2>Сутність графа</h2>
        <p className="mt">Гетерогенний граф подає дані освітнього процесу як об'єкти і зв'язки між ними. Вузол відповідає окремому об'єкту (кандидату, вакансії, навичці, організації), а ребро позначає зв'язок, наприклад «кандидат має навичку» або «вакансія вимагає навичку».</p>
        <p className="mt"><b>Граф один для всіх кандидатів</b> і під кожного окремо не будується. Метрика EES обчислюється раніше і входить у граф як властивість кандидата.</p>
        <p className="mt"><b>Кандидат і вакансія не з'єднані безпосередньо.</b> Їх поєднують спільні сусіди, насамперед навичка, за шляхом <code>person → has_skill → skill ← requires_skill ← vacancy</code>. За такими спільними навичками, організаціями і спеціальностями модель визначає відповідність.</p>
        <h2 className="mt">Складові графа</h2>
        <div className="table-wrap mt"><table className="data"><tbody>
          <tr><td><b>Вузли</b></td><td className="num">{fmt(sch.total_nodes)}</td><td className="note">{sch.nodes.length} типів. Кандидат, вакансія, навичка, категорія навичок, організація, спеціальність, посада, продукт, мова, країна.</td></tr>
          <tr><td><b>Ребра</b></td><td className="num">{fmt(sch.total_edges)}</td><td className="note">{sch.edges.length} тип. {fwd.length} зв'язків, з них {sch.edges.length - fwd.length} мають пряме і зворотне ребро, parent_of однобічне.</td></tr>
          <tr><td><b>Ознаки вузлів</b></td><td className="num">32 і 8</td><td className="note">32 ознаки кандидата (серед них метрика EES і записи блокчейну TEBI) і 8 ознак вакансії. Навички отримують навчальний вектор, решта типів мають власні ознаки.</td></tr>
          <tr><td><b>Ваги зв'язків</b></td><td className="num">α</td><td className="note">Граф зважується під час навчання. Нейронна мережа HGT підбирає ваги механізмом уваги, окремо для кожного типу ребра.</td></tr>
        </tbody></table></div>
      </div>
      <div className="card mt">
        <h2>Схема типів вузлів і ребер</h2>
        <p className="note">Натисніть на вузол або ребро, щоб відкрити опис. Двобічна стрілка позначає пряме і зворотне ребро.</p>
        <svg viewBox="0 0 900 540" className="schema" role="img" aria-label="Схема графу" onMouseLeave={() => setHov(null)}>
          <defs>
            <marker id="arOff" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="9" markerHeight="9" markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--text-2)" /></marker>
            <marker id="arOn" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="12" markerHeight="12" markerUnits="userSpaceOnUse" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--c1)" /></marker>
          </defs>
          {fwd.map(e => {
            const [x1, y1] = POS[e.src], [x2, y2] = POS[e.dst], on = onEdge(e)
            const ev = { onMouseEnter: () => setHov({ k: 'edge', id: e.rel }), onClick: () => setPin({ k: 'edge', id: e.rel }), style: { cursor: 'pointer' } }
            if (e.src === e.dst) return null   // ребро між вузлами одного типу показано рядком у плашці типу
            const t = LT[e.rel] ?? 0.5, mx = x1 + (x2 - x1) * t, my = y1 + (y2 - y1) * t
            const [ax, ay] = edgeEnd(x2, y2, x1, y1), [bx, by] = edgeEnd(x1, y1, x2, y2)
            return <g key={e.rel} {...ev}><line x1={x1} y1={y1} x2={x2} y2={y2} stroke="transparent" strokeWidth={14} />
              <line x1={ax} y1={ay} x2={bx} y2={by} stroke={on ? 'var(--c1)' : 'var(--text-2)'} strokeOpacity={on ? 1 : 0.45} strokeWidth={on ? 3 : 1.4}
                markerStart={on ? 'url(#arOn)' : 'url(#arOff)'} markerEnd={on ? 'url(#arOn)' : 'url(#arOff)'} />
              <text x={mx} y={my - 4} textAnchor="middle" className="elab" style={{ fontWeight: on ? 700 : 400, fill: on ? 'var(--text)' : undefined }}>{e.rel} · {fmt(e.count)}</text></g>
          })}
          {sch.nodes.map(n => { const [x, y] = POS[n.type], on = onNode(n.type); return <g key={n.type} style={{ cursor: 'pointer' }}
            onMouseEnter={() => setHov({ k: 'node', id: n.type })} onClick={() => setPin({ k: 'node', id: n.type })}>
            <rect x={x - 72} y={y - 24} width={144} height={48} rx={10} fill={on ? `color-mix(in srgb, ${TYPE_COLOR[n.type]} 14%, var(--surface))` : 'var(--surface)'} stroke={TYPE_COLOR[n.type]} strokeWidth={on ? 3.2 : 2} />
            <text x={x} y={y - 5} textAnchor="middle" className="nlab">{n.type}</text>
            <text x={x} y={y + 13} textAnchor="middle" className="nsub">{fmt(n.count)} · {n.embedding ? 'embedding' : `${n.features} ознак`}</text>
            </g> })}
        </svg>
        <p className="note">Число біля назви ребра показує кількість в одному напрямку. Ребро parent_of з'єднує категорії навичок між собою, тому лінії на схемі немає.</p>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>Ребро</th><th>Звідки</th><th>Куди</th><th>Ребер</th><th>Напрямок</th><th>Зворотне ребро</th></tr></thead>
          <tbody>{fwd.map(e => <tr key={e.rel} style={{ cursor: 'pointer' }} className={pin?.k === 'edge' && pin.id === e.rel ? 'best' : ''} onClick={() => setPin({ k: 'edge', id: e.rel })}>
            <td><code>{e.rel}</code></td><td>{e.src}</td><td>{e.dst}</td><td className="num">{fmt(e.count)}</td>
            <td>{EDGE_RULE[e.rel]?.[0] === 'немає' ? 'однобічне' : 'двобічне'}</td><td>{EDGE_RULE[e.rel]?.[0] === 'немає' ? 'немає' : <code>{EDGE_RULE[e.rel]?.[0]}</code>}</td></tr>)}</tbody></table></div>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>Тип вузла</th><th>Вузлів</th><th>Ознак</th><th>Коментар</th></tr></thead>
          <tbody>{sch.nodes.map(n => <tr key={n.type} style={{ cursor: 'pointer' }} className={pin?.k === 'node' && pin.id === n.type ? 'best' : ''} onClick={() => setPin({ k: 'node', id: n.type })}>
            <td><b>{n.type}</b></td><td className="num">{fmt(n.count)}</td><td className="num">{n.embedding ? 128 : n.features}</td><td className="note">{NODE_UA[n.type]}</td></tr>)}</tbody></table></div>
      </div>
      <VectorsCard m={m} />
      {pin && <SchemaDetail m={m} sel={pin} />}
      <EgoGraph {...c} />
      <Features {...c} />
    </>
  )
}

const featCols = (role: Role) => COLUMNS.filter(x => x.role === role)
const personGroup = (i: number) => { let k = i; for (const [g, n] of PERSON_GROUPS) { if (k < n) return g; k -= n } return '' }

// Склад вектора ознак кожного з 10 типів вузлів
function VectorsCard({ m }: { m: Ctx['m'] }) {
  const person = featCols('person')
  return (
    <div className="card mt" id="vectors">
      <h2>Вектори ознак вузлів</h2>
      <p className="note">Кожен вузол описано вектором чисел. У таблиці перелічено всі ознаки вектора кожного типу вузла. Натисніть на тип вузла у схемі, щоб побачити опис ознак і значення.</p>
      <div className="table-wrap mt" style={{ maxHeight: 'none' }}><table className="data"><thead><tr><th>Тип вузла</th><th>Чисел</th><th>Склад вектора</th></tr></thead>
        <tbody>{VECTOR_TYPES.map(t => {
          const cols = t === 'person' ? person.map(x => x.ua) : t === 'vacancy' ? featCols('vacancy').map(x => x.ua) : t === 'skill' ? null : NODE_FEATS[t].cols(m.names)
          let k = 0
          return <tr key={t}><td><b>{t}</b><br /><span className="note">{NODE_UA[t]}</span></td><td className="num">{cols ? cols.length : 128}</td>
            <td style={{ whiteSpace: 'normal' }}>{t === 'person'
              ? PERSON_GROUPS.map(([g, n]) => { const part = person.slice(k, k + n); k += n; return <div key={g}><b>{g} ({n}).</b> {part.map(x => x.ua).join('; ')}.</div> })
              : cols ? `${cols.join('; ')}.` : 'Навчальний вектор. Усі 128 чисел модель підбирає під час навчання, вхідних ознак немає.'}</td></tr>
        })}</tbody></table></div>
    </div>)
}

function SchemaDetail({ m, sel }: { m: Ctx['m']; sel: NonNullable<Sel> }) {
  const sch = m.schema
  if (sel.k === 'edge') {
    const e = sch.edges.find(x => x.rel === sel.id && !x.reverse)!
    const [rev, rule] = EDGE_RULE[e.rel] || ['', '']
    return (
      <div className="card mt"><h2>Ребро {e.rel}</h2>
        <div className="table-wrap"><table className="data"><tbody>
          <tr><td>Звідки і куди</td><td><b>{e.src}</b> → <b>{e.dst}</b></td></tr>
          <tr><td>Кількість ребер</td><td>{fmt(e.count)}</td></tr>
          <tr><td>Зворотне ребро</td><td>{rev === 'немає' ? 'немає' : <code>{rev}</code>}{rev !== 'немає' && `, ${e.dst} → ${e.src}, ${fmt(e.count)}`}</td></tr>
          <tr><td>Таблиця бази даних</td><td>{e.table}</td></tr>
          <tr><td>Правило побудови</td><td>{rule}</td></tr>
        </tbody></table></div>
        {e.rel === 'parent_of' && <p className="note mt">{CAT_PARENT.map(([a, b]) => `${m.names.skill_category[a]} → ${m.names.skill_category[b]}`).join(', ')}.</p>}
      </div>)
  }
  const t = sel.id, n = sch.nodes.find(x => x.type === t)!, info = NODE_INFO[t]
  const names = m.names[t] || []
  const ins = sch.edges.filter(e => e.dst === t), outs = sch.edges.filter(e => e.src === t)
  return (
    <div className="card mt"><h2>Вузли {t}, {fmt(n.count)}</h2>
      <div className="table-wrap"><table className="data"><tbody>
        <tr><td>Звідки</td><td>{info.from}</td></tr>
        <tr><td>Вектор ознак</td><td>{info.vec}</td></tr>
        <tr><td>Ребра</td><td>{info.edges}</td></tr>
        <tr><td>Вихідні типи ребер</td><td>{outs.map(e => `${e.rel} → ${e.dst} (${fmt(e.count)})`).join(', ')}</td></tr>
        <tr><td>Вхідні типи ребер</td><td>{ins.map(e => `${e.rel} ← ${e.src} (${fmt(e.count)})`).join(', ')}</td></tr>
      </tbody></table></div>
      {(t === 'person' || t === 'vacancy') && <>
        <h3 className="mt">Вектор ознак, {featCols(t).length} чисел</h3>
        <p className="note">Кожне значення стандартизовано за навчальною вибіркою, z = (x − μ) / σ.</p>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>№</th><th>Ознака</th><th>Зміст</th>{t === 'person' && <th>Група</th>}</tr></thead>
          <tbody>{featCols(t).map((x, i) => <tr key={x.name}><td className="num">{i + 1}</td><td><code>{x.name}</code></td><td style={{ whiteSpace: 'normal' }}>{x.ua}</td>{t === 'person' && <td>{personGroup(i)}</td>}</tr>)}</tbody></table></div>
      </>}
      {t === 'skill_category' && <div className="table-wrap mt"><table className="data"><thead><tr><th>Категорія</th><th>Коренева</th><th>Дочірні категорії</th><th>Навички (in_category)</th><th>Спеціальності (covers)</th></tr></thead>
        <tbody>{names.map((nm, i) => <tr key={nm}><td>[{i}] {nm}</td><td>{CAT_ROOTS.includes(i) ? 'так' : 'ні'}</td>
          <td>{CAT_PARENT.filter(p => p[0] === i).map(p => names[p[1]]).join(', ') || '—'}</td>
          <td style={{ whiteSpace: 'normal' }}>{m.names.skill.filter((_, s) => SKILL_TO_CAT[s] === i).join(', ') || 'немає'}</td>
          <td style={{ whiteSpace: 'normal' }}>{Object.entries(SPEC_COVERS).filter(([, cs]) => cs.includes(i)).map(([sp]) => m.names.specialty[Number(sp)]).join(', ') || 'немає'}</td></tr>)}</tbody></table></div>}
      {t === 'skill' && <div className="table-wrap mt"><table className="data"><thead><tr><th>Навичка</th><th>Категорія</th><th>Стовпець даних</th></tr></thead>
        <tbody>{names.map((nm, i) => { const col = Object.entries(m.skill_to_node).find(([, k]) => k === i)?.[0]
          return <tr key={i}><td>[{i}] {nm}</td><td>{m.names.skill_category[SKILL_TO_CAT[i]]}</td><td>{col ? <code>candidate_skill_{col}{m.vac_skill_cols.includes(col) ? `, vacancy_skill_${col}` : ''}</code> : 'ребер з даних немає'}</td></tr> })}</tbody></table></div>}
      {t === 'specialty' && <div className="table-wrap mt"><table className="data"><thead><tr><th>Спеціальність</th><th>Кандидати (studied)</th><th>Категорії (covers)</th></tr></thead>
        <tbody>{names.map((nm, i) => <tr key={i}><td>[{i}] {nm}</td>
          <td>{Object.entries(m.edu_to_specialty).filter(([, v]) => v === i).map(([k]) => `candidate_education_level = ${k}`).concat(i === 0 ? ['запис у блокчейні'] : []).join(', ') || 'немає'}</td>
          <td>{(SPEC_COVERS[i] || []).map(cIdx => m.names.skill_category[cIdx]).join(', ')}</td></tr>)}</tbody></table></div>}
      {NODE_FEATS[t] && m.node_x?.[t] && <>
        <h3 className="mt">Вектор ознак, {NODE_FEATS[t].cols(m.names).length} чисел</h3>
        <p className="note">{NODE_FEATS[t].rule}</p>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>Вузол</th>{NODE_FEATS[t].cols(m.names).map((cn, k) => <th key={k} className="num">{cn}</th>)}</tr></thead>
          <tbody>{m.node_x[t].map((row, i) => <tr key={i}><td>[{i}] {names[i]}</td>{row.map((v, k) => <td key={k} className="num" style={{ color: v === 0 ? 'var(--muted)' : undefined }}>{n2(v, 3)}</td>)}</tr>)}</tbody></table></div>
      </>}
    </div>)
}

function EgoGraph(c: Ctx) {
  const { m, pair, res } = c
  const vi = pair[1]
  const pN = res.att[0].map(a => ({ t: nodeType(a.et), n: a.node, rel: relName(a.et) }))
  const vN = m.inc_vacancy[vi].map(e => ({ t: nodeType(m.edge_types[e[0]]), n: e[1], rel: relName(m.edge_types[e[0]]) }))
  const key = (x: { t: string; n: number }) => `${x.t}:${x.n}`
  const vk = new Set(vN.map(key)), pk = new Set(pN.map(key))
  const shared = pN.filter(x => vk.has(key(x)))
  const pOnly = pN.filter(x => !vk.has(key(x))), vOnly = vN.filter(x => !pk.has(key(x)))
  // вузли — плашки з підписом усередині (тип[номер] назва, нижче — ребро), лінії — тільки ребра
  const RH = 46, W = 200, WC = 132
  const rows = Math.max(pOnly.length, vOnly.length, shared.length, 3)
  const H = rows * RH + 30
  const XP = 115, XS = 450, XV = 785, PX = 300, VX = 600, CY = H / 2
  const yOf = (i: number, n: number) => (n === 1 ? CY : 15 + RH / 2 + i * ((H - 30 - RH) / Math.max(n - 1, 1)))
  const pill = (x: any, cx: number, cy: number, k: string) => (
    <g key={k}>
      <rect x={cx - W / 2} y={cy - 17} width={W} height={34} rx={9} fill="var(--surface)" stroke={TYPE_COLOR[x.t]} strokeWidth={1.8} />
      <text x={cx} y={cy - 2} textAnchor="middle" className="nsub" style={{ fontWeight: 600, fill: 'var(--text)' }}>{x.t}{nodeName(m, x.t, x.n)}</text>
      <text x={cx} y={cy + 11} textAnchor="middle" className="elab">{fwd(x.rel)}</text>
    </g>)
  const big = (cx: number, label: string, id: string, color: string) => (
    <g><rect x={cx - WC / 2} y={CY - 24} width={WC} height={48} rx={12} fill={color} />
      <text x={cx} y={CY - 4} textAnchor="middle" className="nwhite" style={{ fontSize: 13 }}>{label}</text>
      <text x={cx} y={CY + 13} textAnchor="middle" className="nwhite">{id}</text></g>)
  return (
    <div className="card mt">
      <h2>Вузли і ребра вибраної пари</h2>
      <p className="note">Сусіди першого порядку кандидата {m.candidates[pair[0]]} ({pN.length}) і вакансії {m.vacancies[vi]} ({vN.length}). Спільні сусіди посередині, кожна лінія відповідає 1 ребру.</p>
      <svg viewBox={`0 0 900 ${H}`} className="schema" role="img" aria-label="Підграф пари">
        {pOnly.map((x, i) => <line key={`pl${i}`} x1={PX - WC / 2} y1={CY} x2={XP + W / 2} y2={yOf(i, pOnly.length)} stroke="var(--c1)" strokeOpacity={0.45} />)}
        {vOnly.map((x, i) => <line key={`vl${i}`} x1={VX + WC / 2} y1={CY} x2={XV - W / 2} y2={yOf(i, vOnly.length)} stroke="var(--c2)" strokeOpacity={0.55} />)}
        {shared.map((x, i) => <g key={`sl${i}`}><line x1={PX + WC / 2} y1={CY} x2={XS - W / 2} y2={yOf(i, shared.length)} stroke="var(--c1)" strokeOpacity={0.6} />
          <line x1={VX - WC / 2} y1={CY} x2={XS + W / 2} y2={yOf(i, shared.length)} stroke="var(--c2)" strokeOpacity={0.7} /></g>)}
        {pOnly.map((x, i) => pill(x, XP, yOf(i, pOnly.length), `p${i}`))}
        {vOnly.map((x, i) => pill(x, XV, yOf(i, vOnly.length), `v${i}`))}
        {shared.map((x, i) => pill(x, XS, yOf(i, shared.length), `s${i}`))}
        {big(PX, 'person', m.candidates[pair[0]], 'var(--c1)')}
        {big(VX, 'vacancy', m.vacancies[vi], 'var(--c2)')}
      </svg>
      <div className="table-wrap mt"><table className="data"><thead><tr><th>Вузол</th><th>Ребро</th><th>Сусід</th></tr></thead><tbody>
        {pN.map((x, i) => <tr key={`p${i}`}><td>person</td><td><code>{fwd(x.rel)}</code></td><td>{x.t}{nodeName(m, x.t, x.n)}</td></tr>)}
        {vN.map((x, i) => <tr key={`v${i}`}><td>vacancy</td><td><code>{fwd(x.rel)}</code></td><td>{x.t}{nodeName(m, x.t, x.n)}</td></tr>)}
      </tbody></table></div>
    </div>
  )
}

function Features({ m, pair, cand }: Ctx) {
  const zp = zPerson(m, cand.raw), zv = zVacancy(m, pair[1])
  const T = ({ cols, raw, mu, sd, z }: { cols: string[]; raw: number[]; mu: number[]; sd: number[]; z: number[] }) => (
    <div className="table-wrap" style={{ maxHeight: 420 }}><table className="data"><thead><tr><th>Ознака</th><th>x</th><th>μ</th><th>σ</th><th>z</th></tr></thead>
      <tbody>{cols.map((n, i) => <tr key={n}><td><code>{n.replace(/^(candidate|vacancy)_/, '')}</code></td><td className="num">{n2(raw[i], 3)}</td><td className="num">{n2(mu[i], 2)}</td>
        <td className="num">{n2(sd[i], 2)}</td><td className="num" style={{ color: Math.abs(z[i]) > 1.5 ? 'var(--c2)' : undefined }}><b>{z[i] >= 0 ? '+' : ''}{n2(z[i], 2)}</b></td></tr>)}</tbody></table></div>)
  return (
    <div className="grid g2 mt">
      <div className="card"><h2>Вектор person, {m.person_cols.length} ознаки</h2><p className="note">16 стовпців candidate_* з файлів пар (без candidate_id і 8 рівнів навичок, які стають ребрами has_skill)
          і 16 стовпців person_rich_features.csv. Стандартизація z = (x − μ) / σ, де μ і σ обчислено за {fmt(m.split?.train ?? 7000)} рядками train.csv, тому валідаційні й тестові пари на неї не впливають.</p>
        <T cols={m.person_cols} raw={cand.raw} mu={m.person_mu} sd={m.person_sd} z={zp} /></div>
      <div className="card"><h2>Вектор vacancy, {m.vacancy_cols.length} ознак</h2><p className="note">Стовпці vacancy_* з файлів пар без vacancy_id і 6 ознак навичок, які стають ребрами requires_skill.
          Стандартизація за тими самими рядками train.csv.</p>
        <T cols={m.vacancy_cols} raw={m.vacancy_raw[pair[1]]} mu={m.vacancy_mu} sd={m.vacancy_sd} z={zv} /></div>
    </div>
  )
}

// ═════════════════════ 3. Модель ═════════════════════

export function StepModel(c: Ctx) {
  const { m, pair, res } = c
  const pb = m.params_by_block || {}
  const blocks = [
    { t: 'Вхідні проєкції', d: `10 типів → 128, LayerNorm, GELU, для skill Embedding ${m.names.skill.length} × 128`, p: pb.projections },
    { t: 'HGTConv 1', d: '4 голови × 32, матриці K і V на кожен із 31 типу ребер', p: (pb.conv1 || 0) + (pb.norms || 0) / 3 },
    { t: 'HGTConv 2', d: 'залишкове з\'єднання, LayerNorm, GELU', p: (pb.conv2 || 0) + (pb.norms || 0) / 3 },
    { t: 'HGTConv 3', d: 'радіус 3 кроки графом', p: (pb.conv3 || 0) + (pb.norms || 0) / 3 },
    { t: 'Гібридний класифікатор', d: '128 + 128 + 32 + 8 = 296 → 256 → 64 → 1, sigmoid', p: pb.classifier },
  ]
  const vInc = m.inc_vacancy[pair[1]].map(e => ({ et: m.edge_types[e[0]], node: e[1], w: [e[2], e[3], e[4]] }))
  const pInc = res.att[0].map((a, i) => ({ et: a.et, node: a.node, w: res.att.map(l => l[i].w) }))
  return (
    <>
      <Head n={4} title="Модель Schema GNN v9" sub={`${fmt(m.n_params)} параметрів. Три шари HGTConv передають повідомлення між вузлами з окремою увагою для кожного типу ребра.`} />
      <div className="arch-flow">
        {blocks.map((b, i) => <div key={b.t} className="arch-step"><b>{b.t}</b><span>{b.d}</span>{b.p ? <em>{fmt(Math.round(b.p))} пар.</em> : null}{i < blocks.length - 1 && <i>→</i>}</div>)}
      </div>
      <div className="card mt"><h2>Як модель обчислює вектори</h2>
        <p className="note">τ(i) — тип вузла i, r — тип ребра j → i, d = 32 — розмір однієї голови уваги, l = 1, 2, 3 — номер шару.</p>
        <div className="formula mt">1) вхід: h⁰ᵢ = GELU(LayerNorm(W_τ(i) xᵢ + b)); для навичок h⁰ᵢ — навчальний вектор Embedding</div>
        <div className="formula mt">2) запит і ключ: qᵢ = Q_τ(i) hᵢ, kⱼ = K_τ(j) hⱼ; увага αᵢⱼ = softmaxⱼ( (qᵢ · W_r^att kⱼ) · μ_r / √d ) за всіма вхідними ребрами вузла i</div>
        <div className="formula mt">3) повідомлення: mᵢⱼ = W_r^msg V_τ(j) hⱼ; агрегація: ĥᵢ = A_τ(i) GELU( Σⱼ αᵢⱼ mᵢⱼ ), 4 голови склеюються в 128 чисел</div>
        <div className="formula mt">4) пропуск HGTConv: oᵢ = s·ĥᵢ + (1 − s)·hᵢ, s = sigmoid(навчений параметр типу вузла)</div>
        <div className="formula mt">5) після шару: hᵢ^(l+1) = GELU(LayerNorm(oᵢ + hᵢ^(l))), на шарах 1 і 2 ще dropout 0,5 під час навчання</div>
        <div className="formula mt">6) класифікатор: z = [h_person; h_vacancy; x_person; x_vacancy] (128 + 128 + 32 + 8 = 296) → Linear 256, LayerNorm, GELU, Dropout 0,5 → Linear 64, GELU, Dropout 0,25 → Linear 1; p = σ(логіт)</div>
        <p className="note mt">Для кожного з 31 типу ребер свої матриці W_r^att, W_r^msg і пріоритет μ_r, для кожного з 10 типів вузлів свої Q, K, V, A. Тому повідомлення «навичка → кандидат» і «організація → кандидат» обробляються різними параметрами.</p>
      </div>
      <AttentionFlow title={`Увага на ребрах вузла person ${m.candidates[pair[0]]}`} items={pInc} m={m} target="person" />
      <AttentionFlow title={`Увага на ребрах вузла vacancy ${m.vacancies[pair[1]]}`} items={vInc} m={m} target="vacancy" />
      <p className="note mt">Вага α дорівнює частці уваги, яку вузол-отримувач віддає сусіду (softmax за всіма вхідними ребрами, середнє за 4 головами), сума ваг на кожному шарі дорівнює 1.
        На шарі 2 стан сусіда вже містить його власних сусідів, на шарі 3 містить сусідів другого порядку, тому вузол навички несе інформацію про вакансії, що вимагають навичку.</p>
    </>
  )
}

function AttentionFlow({ title, items, m, target }: { title: string; items: { et: string; node: number; w: number[] }[]; m: any; target: string }) {
  const n = items.length, rowH = 28, H = Math.max(n * rowH + 50, 140)
  const X = [300, 500, 700], cy = H / 2 + 10, yi = (i: number) => 40 + i * rowH
  const col = TYPE_COLOR[target]
  return (
    <div className="card mt">
      <h2>{title}</h2>
      <svg viewBox={`0 0 900 ${H}`} className="schema" role="img" aria-label={title}>
        {[0, 1, 2].map(l => <text key={l} x={X[l]} y={20} textAnchor="middle" className="nlab">Шар {l + 1}</text>)}
        <text x={850} y={20} textAnchor="middle" className="nlab">до класифікатора</text>
        {items.map((it, i) => <g key={`t${i}`}><rect x={4} y={yi(i) - 11} width={176} height={22} rx={7} fill="var(--surface)" stroke={TYPE_COLOR[nodeType(it.et)]} strokeWidth={1.5} />
          <text x={92} y={yi(i) + 4} textAnchor="middle" className="nsub" style={{ fill: 'var(--text)' }}>{nodeType(it.et)}{nodeName(m, nodeType(it.et), it.node)}</text></g>)}
        {[0, 1, 2].map(l => items.map((it, i) => {
          const w = it.w[l]
          return <g key={`${l}-${i}`}>
            <circle cx={X[l] - 110} cy={yi(i)} r={4} fill={TYPE_COLOR[nodeType(it.et)]} />
            <line x1={X[l] - 106} y1={yi(i)} x2={X[l] - 16} y2={cy} stroke={col} strokeOpacity={0.15 + 0.85 * Math.min(1, w * 3)} strokeWidth={0.6 + 9 * w} />
          </g>
        }))}
        {[0, 1].map(l => <line key={`r${l}`} x1={X[l] + 16} y1={cy} x2={X[l + 1] - 16} y2={cy} stroke={col} strokeWidth={3} markerEnd="url(#ar2)" />)}
        <line x1={X[2] + 16} y1={cy} x2={815} y2={cy} stroke={col} strokeWidth={3} markerEnd="url(#ar2)" />
        <defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill={col} /></marker></defs>
        {X.map((x, l) => <g key={`n${l}`}><circle cx={x} cy={cy} r={16} fill={col} /><text x={x} y={cy + 4} textAnchor="middle" className="nwhite">h{l + 1}</text></g>)}
      </svg>
      <div className="table-wrap"><table className="data"><thead><tr><th>Сусід</th><th>Ребро</th><th>α шар 1</th><th>α шар 2</th><th>α шар 3</th></tr></thead>
        <tbody>{items.map((it, i) => <tr key={i}><td>{nodeType(it.et)}{nodeName(m, nodeType(it.et), it.node)}</td><td><code>{fwd(relName(it.et))}</code></td>
          {it.w.map((w, l) => <td key={l} className="num">{n2(w, 3)}</td>)}</tr>)}</tbody></table></div>
    </div>
  )
}

// ═════════════════════ 4. Навчання ═════════════════════

export function StepTraining(c: Ctx) {
  const { m } = c
  const d = DISSERTATION.table48
  const te = m.pairs.filter(p => p[4] === 2)
  const cm = { tp: 0, fp: 0, fn: 0, tn: 0 }
  for (const p of te) { if (p[3] >= 0.5) { if (p[2]) cm.tp++; else cm.fp++ } else if (p[2]) cm.fn++; else cm.tn++ }
  const rowsM: [string, string, number][] = [['AUC-ROC', 'auc_roc', d.auc_roc], ['F1', 'f1', d.f1], ['Accuracy', 'accuracy', d.accuracy], ['Precision', 'precision', d.precision], ['Recall', 'recall', d.recall]]
  return (
    <>
      <Head n={5} title="Навчання і якість" sub={`7 000 навчальних, 1 500 валідаційних і 1 500 тестових пар. AdamW, OneCycleLR, BCE зі згладжуванням міток, ${m.max_epochs || 200} епох; для тесту береться контрольна точка з найкращим валідаційним AUC-ROC.`} />
      <TrainingProcedure {...c} />
      <div className="grid g2 mt">
        <div className="card"><h2>Метрики на тестовій вибірці</h2>
          <div className="table-wrap"><table className="data"><thead><tr><th>Метрика</th><th>Дисертація</th><th>Модель застосунку</th></tr></thead>
            <tbody>{rowsM.map(([l, k, v]) => <tr key={k}><td>{l}</td><td className="num">{n2(v, 4)}</td><td className="num"><b>{n2(m.test[k], 4)}</b></td></tr>)}
              <tr><td>Найкраща епоха</td><td className="num">{d.best_epoch}</td><td className="num">{m.best_epoch}</td></tr>
              <tr><td>Параметрів</td><td className="num">{fmt(d.params)}</td><td className="num">{fmt(m.n_params)}</td></tr></tbody></table></div>
          <p className="note mt">Модель застосунку навчена тим самим кодом і з тими самими гіперпараметрами (seed {m.seed}). У дисертації 5 запусків дали AUC-ROC від {n2(DISSERTATION.seeds.min, 4)} до {n2(DISSERTATION.seeds.max, 4)}.</p>
        </div>
        <div className="card"><h2>Матриця помилок, тест</h2>
          <div className="cm">
            <span /><b>прогноз 1</b><b>прогноз 0</b>
            <b>мітка 1</b><div className="cm-c ok">{cm.tp}<small>TP</small></div><div className="cm-c bad">{cm.fn}<small>FN</small></div>
            <b>мітка 0</b><div className="cm-c bad">{cm.fp}<small>FP</small></div><div className="cm-c ok">{cm.tn}<small>TN</small></div>
          </div>
          <p className="note mt">Поріг 0,5. Пару можна відкрити зі списку «Інша пара» вгорі, кожну видно з її результатом TP, FP, FN, TN.</p>
        </div>
      </div>
      {m.history && <div className="card mt"><h2>Динаміка AUC-ROC</h2>
        <ResponsiveContainer width="100%" height={280}><LineChart data={m.history} margin={{ left: 0, right: 16, top: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" /><XAxis dataKey="epoch" /><YAxis domain={[0.4, 1]} /><Tooltip /><Legend />
          <Line dataKey="train_auc" name="навчальна" stroke="var(--c1)" dot={false} strokeWidth={2} />
          <Line dataKey="val_auc" name="валідаційна" stroke="var(--c2)" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div>}
      {m.history && <div className="card mt"><h2>Результати кожної епохи</h2>
        <p className="note">{m.history.length} епох{m.train_seconds ? `, загальний час навчання ${fmt(Math.round(m.train_seconds / 60))} хв` : ''}. Стовпець «Час епохи» — тривалість лише цієї епохи. Виділено епоху, чиї ваги використовує застосунок.</p>
        <div className="table-wrap epochs"><table className="data"><thead><tr><th>Епоха</th><th>Train loss</th><th>Val loss</th><th>Train AUC</th><th>Val AUC</th><th>Найкраща Val AUC</th><th>Час епохи, с</th></tr></thead>
          <tbody>{(() => { let best = 0; return m.history.map(e => { best = Math.max(best, e.val_auc); return (
            <tr key={e.epoch} className={e.epoch === m.best_epoch ? 'best' : ''}><td className="num">{e.epoch}</td><td className="num">{fx(e.train_loss, 4)}</td><td className="num">{fx(e.val_loss, 4)}</td>
              <td className="num">{fx(e.train_auc, 4)}</td><td className="num">{fx(e.val_auc, 4)}</td><td className="num">{fx(best, 4)}</td><td className="num">{e.sec != null ? fx(e.sec, 1) : '—'}</td></tr>) }) })()}</tbody></table></div></div>}
      <div className="card mt"><h2>Версії моделі</h2>
        <div className="table-wrap"><table className="data"><thead><tr><th>Версія</th><th>Типів вузлів</th><th>AUC-ROC</th><th>F1</th><th style={{ minWidth: 200 }} /></tr></thead>
          <tbody>{DISSERTATION.versions.map(([v, a, f, n]) => <tr key={v} className={v.startsWith('v9') ? 'best' : ''}><td>{v}</td><td className="num">{n}</td><td className="num">{n2(a, 4)}</td><td className="num">{n2(f, 4)}</td>
            <td><div className="bar"><i style={{ width: `${Math.max(0, (a - 0.5) / 0.5) * 100}%`, background: 'var(--c1)' }} /></div></td></tr>)}</tbody></table></div></div>
    </>
  )
}

// ═════════════════════ 5. Вихід ═════════════════════

// поля анкети: досвід у місяцях (у даних роки), EES рахується формулою з кількостей і давності
const EDIT: { col: string; label: string; opts?: [number, string][]; months?: boolean }[] = [
  { col: 'candidate_years_experience', label: 'Стаж роботи, місяців', months: true },
  { col: 'candidate_endorsements_count', label: 'Рекомендацій' },
  { col: 'candidate_english_level', label: 'Англійська', opts: [[1, 'A1'], [2, 'A2'], [3, 'B1'], [4, 'B2'], [5, 'C1'], [6, 'C2']] },
  { col: 'candidate_education_level', label: 'Освіта', opts: [[1, 'бакалавр'], [2, 'магістр']] },
  { col: 'candidate_blockchain_verified', label: 'Записи в блокчейні TEBI', opts: [[0, 'немає'], [1, 'є']] }, { col: 'candidate_gpa', label: 'Середній бал' },
]
const EES_INPUTS = ['candidate_endorsements_count']

const WHY_EDGE: Record<string, string> = {
  rev_has_skill: 'навички (has_skill)', rev_worked: 'організації (worked_at)', spoken_by: 'мови (speaks)', has_citizen: 'країна (from_country)',
  enrolled: 'спеціальність (studied)', targeted_by: 'посада (targets_position)', has_contributor: 'продукти (contributes_to)',
}

// кількості стажувань і проєктів та EES перераховуються з переліку записів досвіду
function withEes(m: Ctx['m'], x: Cand): Cand {
  const at = (n: string) => m.person_cols.indexOf(n)
  x.raw[at('candidate_internships_count')] = x.exp.filter(e => e[0] === 0).length
  x.raw[at('candidate_projects_count')] = x.exp.filter(e => e[0] === 1).length
  x.raw[at('candidate_ees_score')] = eesOf(x.exp, x.raw[at('candidate_endorsements_count')], m.cand_skill_cols.filter((_, i) => x.skills[i] > 0)).value
  return x
}

export function StepOutput(c: Ctx) {
  const { m, pair, cand, base, res, edited, setEdit } = c
  const vi = pair[1]
  const baseP = useMemo(() => score(m, base, vi).p, [m, base, vi])
  const why = useMemo(() => {
    const edges = m.person_in_edges.filter(et => res.att[0].some(a => a.et === et))
      .map(et => ({ l: `без: ${WHY_EDGE[relName(et)] || relName(et)}`, d: score(m, cand, vi, new Set([et])).p - res.p }))
    const feats = m.person_cols.map((col, i) => {
      const raw = [...cand.raw]; raw[i] = m.person_mu[i]
      return { l: `${col.replace(/^candidate_/, '')} = середнє`, d: score(m, { ...cand, raw }, vi).p - res.p }
    })
    return { edges: edges.sort((a, b) => Math.abs(b.d) - Math.abs(a.d)), feats: feats.sort((a, b) => Math.abs(b.d) - Math.abs(a.d)).slice(0, 8) }
  }, [m, cand, vi, res.p])
  const set = (f: (c: Cand) => Cand) => setEdit(f({ raw: [...cand.raw], skills: [...cand.skills], orgs: [...cand.orgs], exp: cand.exp.map(e => [...e] as Cand['exp'][number]) }))
  const maxD = Math.max(0.01, ...why.edges.map(x => Math.abs(x.d)), ...why.feats.map(x => Math.abs(x.d)))
  const Bar = ({ l, d }: { l: string; d: number }) => (
    <div className="why-row"><span>{l}</span>
      <div className="why-bar"><div>{d < 0 && <i style={{ width: `${(-d / maxD) * 100}%`, background: 'var(--c2)', marginLeft: 'auto' }} />}</div>
        <div>{d > 0 && <i style={{ width: `${(d / maxD) * 100}%`, background: 'var(--c3)' }} />}</div></div>
      <b style={{ color: Math.abs(d) < 5e-4 ? 'var(--muted)' : d > 0 ? 'var(--c3)' : 'var(--c2)' }}>{Math.abs(d) < 5e-4 ? '0,0' : `${d > 0 ? '+' : '−'}${n2(Math.abs(d) * 100, 1)}`}</b></div>)
  return (
    <>
      <Head n={6} title="Вихід моделі" sub="Класифікатор об'єднує вектори вузлів після трьох шарів з вихідними ознаками і дає ймовірність відповідності." />
      <div className="card">
        <div className="vec296">
          <div style={{ flex: 128, background: 'var(--c1)' }}>person після HGT · 128</div>
          <div style={{ flex: 128, background: 'var(--c2)' }}>vacancy після HGT · 128</div>
          <div style={{ flex: 32, background: 'var(--c6)' }}>32</div>
          <div style={{ flex: 8, background: 'var(--c5)' }}>8</div>
        </div>
        <p className="note" style={{ marginTop: 6 }}>296 чисел: два вектори вузлів після 3 шарів, 32 вихідні ознаки person і 8 вихідних ознак vacancy без обробки графом → 256 → 64 → 1 → sigmoid.</p>
        <div className="grid g4 mt">
          <div className="stat accent"><div className="label">Ймовірність відповідності</div><div className="value">{n2(res.p, 3)}</div><div className="sub">логіт {n2(res.logit, 3)}</div></div>
          <div className="stat"><div className="label">Рішення при порозі 0,5</div><div className="value">{res.p >= 0.5 ? 'підходить' : 'не підходить'}</div></div>
          <div className="stat"><div className="label">Мітка в даних</div><div className="value">{pair[2]}</div><div className="sub">match_score {n2(m.match_score[c.pi], 3)}</div></div>
          <div className="stat"><div className="label">Результат</div><div className="value">{(res.p >= 0.5) === !!pair[2] ? 'збіг' : 'помилка'}</div>
            <div className="sub">{edited ? `до змін ${n2(baseP, 3)}` : 'дані без змін'}</div></div>
        </div>
      </div>
      <div className="grid g2 mt">
        <div className="card"><h2>Внесок ребер і ознак у відповідь</h2>
          <p className="note">Зміна ймовірності, процентних пунктів, якщо прибрати тип ребер кандидата або замінити ознаку середнім значенням.</p>
          <h3 className="mt">Ребра кандидата</h3>{why.edges.map(x => <Bar key={x.l} {...x} />)}
          <h3 className="mt">Ознаки кандидата, найвпливовіші</h3>{why.feats.map(x => <Bar key={x.l} {...x} />)}
        </div>
        <div className="card"><div className="card-head"><h2>Інший кандидат на ту саму вакансію</h2>{edited && <button className="btn" onClick={() => setEdit(null)}>Повернути дані</button>}</div>
          <p className="note">Введені значення замінюють ознаки вузла person, а його ребра будуються з них за правилами графу (навички → has_skill, досвід → targets_position, освіта → studied …).
            Вакансія, решта графу і ваги навченої моделі не змінюються, тому результатом є ймовірність відповідності введеного кандидата вакансії {m.vacancies[vi]}.</p>
          {edited && <div className="alert mt"><b>{n2(baseP, 3)} → {n2(res.p, 3)}</b>&nbsp;ймовірність до і після змін</div>}
          <div className="grid g2 mt">
            {EDIT.map(f => { const i = m.person_cols.indexOf(f.col); return <label key={f.col} className="field">{f.label}
              {f.opts ? <select className="input" value={Math.round(cand.raw[i])} onChange={e => set(x => { x.raw[i] = Number(e.target.value); return x })}>
                {f.opts.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
                : <input className="input" type="number" min={0} step={1} value={f.months ? Math.round(cand.raw[i] * 12) : Math.round(cand.raw[i])}
                  onChange={e => set(x => { const v = Math.max(0, Math.round(Number(e.target.value) || 0)); x.raw[i] = f.months ? v / 12 : v; return EES_INPUTS.includes(f.col) ? withEes(m, x) : x })} />}</label> })}
          </div>
          <div className="field mt">Стажування і проєкти
            <div className="table-wrap" style={{ marginTop: 6 }}><table className="data"><thead><tr><th>Тип</th><th>Тривалість, міс.</th><th>Давність, міс.</th><th /></tr></thead><tbody>
              {cand.exp.map((e, k) => <tr key={k}>
                <td><select className="input" value={e[0]} onChange={ev => set(x => { x.exp[k][0] = Number(ev.target.value); return withEes(m, x) })}><option value={0}>стажування</option><option value={1}>проєкт</option></select></td>
                <td><input className="input" type="number" min={1} step={1} value={e[1]} onChange={ev => set(x => { x.exp[k][1] = Math.max(1, Math.round(Number(ev.target.value) || 1)); return withEes(m, x) })} /></td>
                <td><input className="input" type="number" min={0} step={1} value={Math.round(e[2] * 12)} onChange={ev => set(x => { x.exp[k][2] = Math.max(0, Math.round(Number(ev.target.value) || 0)) / 12; return withEes(m, x) })} /></td>
                <td><button className="btn" onClick={() => set(x => { x.exp.splice(k, 1); return withEes(m, x) })}>Прибрати</button></td></tr>)}
            </tbody></table></div>
            <div className="row" style={{ marginTop: 8 }}><button className="btn" onClick={() => set(x => { x.exp.push([0, 2, 0]); return withEes(m, x) })}>Додати стажування</button>
              <button className="btn" onClick={() => set(x => { x.exp.push([1, 3, 0]); return withEes(m, x) })}>Додати проєкт</button></div>
            <p className="note" style={{ marginTop: 6 }}>Кількість стажувань, кількість проєктів і EES = {n2(cand.raw[m.person_cols.indexOf('candidate_ees_score')], 3)} перераховуються з переліку.</p>
          </div>
          <div className="field mt">Рівні навичок від 0 до 5 (за рівня 0 ребра has_skill немає)
            <div className="grid g4" style={{ gap: 8, marginTop: 6 }}>
              {m.cand_skill_cols.map((s, i) => <label key={s} className="field" style={{ fontSize: '.9rem' }}>{s}
                <select className="input" value={cand.skills[i]} onChange={e => set(x => { x.skills[i] = Number(e.target.value); return x })}>
                  {[0, 1, 2, 3, 4, 5].map(v => <option key={v} value={v}>{v}</option>)}</select></label>)}
            </div></div>
        </div>
      </div>
    </>
  )
}
