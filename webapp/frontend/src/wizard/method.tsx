// Крок «Метод»: суть методу, складові, етапи взаємодії; картки походження даних (правило мітки) і процедури навчання.
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts'
import { fmt } from '../api'
import { Head } from './steps'
import type { Ctx } from './Wizard'
import type { Cand, V9 } from './v9'

const n = (v: number, d = 2) => fmt(Math.round(v * 10 ** d) / 10 ** d)

// ═════════════════════ 1. Метод ═════════════════════

const PARTS: { t: string; what: string; how: string; step: number }[] = [
  { t: 'Дані', step: 1, what: 'Пари «кандидат — вакансія» з міткою відповідності 0 або 1. 32 ознаки кандидата (освіта, досвід, EES, GitHub, записи блокчейну TEBI, стажування, оцінки, дуальна освіта) і 8 ознак вакансії (рівень, зарплата, вимога до досвіду, компанія).',
    how: 'train.csv, validation.csv, test.csv, person_rich_features.csv, candidate_experience.csv' },
  { t: 'Показник EES', step: 1, what: 'Experience Equivalence Score переводить навчальний досвід (стажування, навчальні проєкти, рекомендації) в еквівалент стажу роботи в роках, щоб порівнювати кандидата з вимогою вакансії. Є добутком 5 складових, а саме базового досвіду, підтверджень, поєднання навичок, згасання давнього досвіду і порогового бонусу. Обчислюється до побудови графа.',
    how: 'utils/helpers.calculate_ees, стовпець candidate_ees_score' },
  { t: 'Гетерогенний граф', step: 2, what: '10 типів вузлів (кандидат, вакансія, навичка, категорія навичок, організація, мова, країна, спеціальність, посада, продукт) і 31 тип ребер. Складається з вузлів, ребер, ознак вузлів і ваг зв\'язків. Кандидат і вакансія пов\'язуються не напряму, а через спільні навички, організації, спеціальності й посади.',
    how: 'scripts/train_gat_hetero_v9.py, build_hetero_graph_v9' },
  { t: 'Вхідні проєкції', step: 3, what: 'Кожен тип вузла має власний шар Linear → LayerNorm → GELU, що переводить його ознаки у вектор із 128 чисел; навички не мають ознак і отримують навчальний вектор Embedding.',
    how: 'SchemaGNN_V9.projections' },
  { t: 'Енкодер HGT', step: 3, what: 'Три шари HGTConv (Heterogeneous Graph Transformer), по 4 голови уваги. На кожному шарі вузол збирає повідомлення від сусідів з окремими матрицями для кожного типу ребра і вагою уваги α; після шару — залишкове з\'єднання, LayerNorm, GELU. За три шари до кандидата доходить інформація з відстані до трьох ребер.',
    how: 'SchemaGNN_V9.convs, norms' },
  { t: 'Гібридний класифікатор', step: 5, what: 'Склеює вектор кандидата і вектор вакансії після HGT (128 + 128) з вихідними ознаками кандидата і вакансії (32 + 8) — 296 чисел — і пропускає через 256 → 64 → 1 нейрон; сигмоїда дає ймовірність відповідності.',
    how: 'SchemaGNN_V9.classifier' },
  { t: 'Навчання', step: 4, what: '200 епох на 7 000 навчальних парах: AdamW, розклад OneCycleLR, бінарна крос-ентропія зі згладжуванням міток і вагою позитивного класу, регуляризація dropout, маскування ознак і випадкове вимикання ребер. Ваги беруться з епохи з найкращим AUC-ROC на 1 500 валідаційних парах.',
    how: 'webapp/train_v9.py, models/gat/gat_schema_v9_webapp.pth' },
  { t: 'Застосування в браузері', step: 5, what: 'Ваги навченої моделі вивантажено у файл v9.json; браузер повторює розрахунок PyTorch для кандидата (різниця ймовірності до 6·10⁻⁵) і перераховує прогноз, коли ви змінюєте анкету кандидата.',
    how: 'webapp/export_v9.py, src/wizard/v9.ts' },
]

const STAGES: { t: string; step: number; you: string; see: string }[] = [
  { t: 'Метод', step: 0, you: 'Прочитайте сутність методу, 6 етапів і опис метрики EES.', see: 'Етапи методу, 5 складових EES, складові методу, ключові числа моделі.' },
  { t: 'Дані', step: 1, you: 'Перегляньте файли і стовпці, відфільтруйте стовпці за роллю в графі, подивіться, як отримано мітку і EES вибраної пари.', see: 'Розміри вибірок, роль кожного стовпця, значення поточної пари, покроковий розрахунок мітки за правилом і показника EES.' },
  { t: 'Граф', step: 2, you: 'Наведіть курсор на тип вузла або ребра на схемі, натисніть, щоб відкрити опис; перегляньте сусідів кандидата і вакансії.', see: 'Схему 10 типів вузлів і 31 типу ребер з кількостями, звідки береться кожен тип вузла, ребра поточної пари.' },
  { t: 'Модель', step: 3, you: 'Перегляньте блоки моделі і діаграму уваги для кандидата.', see: 'Кількість параметрів кожного блоку, ваги уваги α кожного сусіда на трьох шарах.' },
  { t: 'Навчання', step: 4, you: 'Перегляньте процедуру навчання, гіперпараметри, графіки і таблицю 200 епох.', see: 'Як і на чому навчалась модель, швидкість навчання за епохами, метрики на тесті, матрицю помилок, результати кожної епохи.' },
  { t: 'Вихід', step: 5, you: 'Перегляньте ймовірність для пари; змініть анкету кандидата (досвід, навички, освіту, стажування) і спостерігайте, як змінюється прогноз.', see: 'Ймовірність відповідності, рішення при порозі 0,5, внесок ребер і ознак, прогноз для введеного кандидата.' },
]

export function StepMethod({ m, go }: Ctx) {
  const sch = m.schema
  const flow = [
    ['Вхідні дані', 'освіта, стажування і проєкти з термінами, навички, записи блокчейну TEBI'],
    ['Метрика EES', 'навчальний досвід переводиться в еквівалент стажу роботи в роках'],
    ['Гетерогенний граф', 'кандидати, вакансії та їхні зв\'язки, EES є 1 з 32 ознак кандидата'],
    ['Шари HGTConv', '3 шари, 4 голови уваги, навчання підбирає ваги зв\'язків'],
    ['Гібридний класифікатор', 'вектори графа разом з вихідними ознаками, 296 → 256 → 64 → 1'],
    ['Рішення', 'ймовірність p від 0 до 1, за p ≥ 0,5 кандидат відповідає вакансії'],
  ]
  return (
    <>
      <Head n={1} title="Метод" sub="Оцінка відповідності кандидата вакансії гетерогенною графовою нейронною мережею Schema GNN v9 з показником еквівалентного досвіду EES." />
      <div className="card"><h2>Сутність методу</h2>
        <div className="lead mt">Відповідність кандидата вакансії визначається за спільними навичками, організаціями і спеціальностями, які з'єднують кандидата і вакансію в гетерогенному графі освітнього процесу.</div>
        <p className="mt">Таблична модель бачить лише ознаки однієї пари. Граф показує всю систему «освіта і бізнес», тому кандидат отримує інформацію від своїх навичок, організацій і спеціальності, а через них від вакансій, які вимагають тих самих навичок.</p>
      </div>
      <div className="card mt"><h2>Етапи методу</h2>
        <div className="stages mt">{flow.map(([a, b], i) => <div key={a} className="stage"><b>{i + 1}. {a}</b><span>{b}</span></div>)}</div>
      </div>
      <div className="card mt"><h2>Метрика EES</h2>
        <div className="lead mt">EES (Experience Equivalence Score) переводить навчальний досвід, стажування і проєкти випускника в еквівалент стажу роботи в роках.</div>
        <div className="formula mt">EES = base<sup>0,8</sup> × endorsement × synergy × time_decay × threshold_bonus, не більше 5</div>
        <div className="table-wrap mt"><table className="data"><tbody>
          <tr><td><b>base</b></td><td>базовий досвід, перші місяці стажування мають найбільшу вагу</td></tr>
          <tr><td><b>endorsement</b></td><td>підтвердження навичок роботодавцями і менторами, кожне наступне додає менше</td></tr>
          <tr><td><b>synergy</b></td><td>бонус за поєднання навичок одного технологічного стеку</td></tr>
          <tr><td><b>time_decay</b></td><td>цінність давнього досвіду поступово згасає</td></tr>
          <tr><td><b>threshold_bonus</b></td><td>сигмоїдний бонус біля порогу base = 2</td></tr>
        </tbody></table></div>
        <p className="mt"><b>EES обчислюється до побудови графа</b> і є властивістю кандидата, а не графа. Для розрахунку у вхідних даних потрібні записи про стажування і проєкти із зазначенням тривалості й давності. Без таких записів EES дорівнює 0.</p>
        <button className="btn mt" onClick={() => go(1)}>Розрахунок EES для вибраного кандидата</button>
      </div>
      <div className="grid g4 mt">
        <div className="stat"><div className="label">Пар у датасеті</div><div className="value">{fmt((m.split?.train ?? 7000) + (m.split?.val ?? 1500) + (m.split?.test ?? 1500))}</div><div className="sub">{fmt(m.candidates.length)} кандидатів, {fmt(m.vacancies.length)} вакансій</div></div>
        <div className="stat"><div className="label">Граф</div><div className="value">{fmt(sch.total_nodes)}</div><div className="sub">вузли, ребер {fmt(sch.total_edges)}</div></div>
        <div className="stat"><div className="label">Параметрів моделі</div><div className="value">{fmt(m.n_params)}</div><div className="sub">3 шари HGTConv, hidden 128</div></div>
        <div className="stat"><div className="label">AUC-ROC на тесті</div><div className="value">{n(m.test.auc_roc, 4)}</div><div className="sub">F1 {n(m.test.f1, 4)}, найкраща епоха {m.best_epoch} з {m.max_epochs || 200}</div></div>
      </div>
      <div className="card mt"><h2>Складові методу</h2>
        <div className="table-wrap mt" style={{ maxHeight: 'none' }}><table className="data"><thead><tr><th>Складова</th><th>Що робить</th><th>Реалізація</th><th>Крок</th></tr></thead>
          <tbody>{PARTS.map(p => <tr key={p.t}><td><b>{p.t}</b></td><td style={{ whiteSpace: 'normal', minWidth: 360 }}>{p.what}</td><td style={{ whiteSpace: 'normal' }} className="note"><code>{p.how}</code></td>
            <td><button className="btn" onClick={() => go(p.step)}>{p.step + 1}</button></td></tr>)}</tbody></table></div></div>
      <div className="card mt"><h2>Етапи роботи з майстром</h2>
        <p className="note">Одна вибрана пара кандидата і вакансії проходить через усі кроки; змінити пару можна кнопкою «Інша пара» вгорі. Переходьте між кроками кнопками вгорі або внизу сторінки.</p>
        <div className="table-wrap mt" style={{ maxHeight: 'none' }}><table className="data"><thead><tr><th>Крок</th><th>Що зробити</th><th>Що побачите</th><th /></tr></thead>
          <tbody>{STAGES.map(s => <tr key={s.t}><td><b>{s.step + 1}. {s.t}</b></td><td style={{ whiteSpace: 'normal', minWidth: 280 }}>{s.you}</td><td style={{ whiteSpace: 'normal', minWidth: 280 }} className="note">{s.see}</td>
            <td>{s.step > 0 && <button className="btn" onClick={() => go(s.step)}>Відкрити</button>}</td></tr>)}</tbody></table></div></div>
    </>
  )
}

// ═════════════════════ Дані: як отримано мітку ═════════════════════

const S6 = ['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker']

export function ruleOf(m: V9, cand: Cand, vi: number) {
  const g = (k: string) => cand.raw[m.person_cols.indexOf(k)], vr = (k: string) => m.vacancy_raw[vi][m.vacancy_cols.indexOf(k)]
  const rows: [string, string, number][] = []
  const ees = g('candidate_ees_score'), req = vr('vacancy_required_experience')
  rows.push(['Досвід: EES порівняно з вимогою вакансії', `EES ${n(ees, 3)}, вимога ${n(req, 3)} р.; ≥ вимоги +0,25, ≥ 80% вимоги +0,15, інакше −0,10`, ees >= req ? 0.25 : ees >= 0.8 * req ? 0.15 : -0.10])
  let need = 0, hit = 0
  const lst: string[] = []
  for (const s of S6) {
    if (m.vacancy_skills[vi][m.vac_skill_cols.indexOf(s)] === 1) { need++; const l = cand.skills[m.cand_skill_cols.indexOf(s)]; if (l >= 3) hit++; lst.push(`${s} ${l}`) }
  }
  const r = need ? hit / need : 0
  rows.push(['Навички: частка вимог вакансії, які кандидат має на рівні ≥ 3', need ? `${hit} з ${need} (${lst.join(', ')}); ≥ 80% +0,20, ≥ 60% +0,10, < 40% −0,15` : 'вакансія не вимагає навичок',
    need ? (r >= 0.8 ? 0.2 : r >= 0.6 ? 0.1 : r < 0.4 ? -0.15 : 0) : 0])
  rows.push(['Запис у блокчейні TEBI', `candidate_blockchain_verified = ${g('candidate_blockchain_verified')}; є запис +0,08`, g('candidate_blockchain_verified') === 1 ? 0.08 : 0])
  rows.push(['Рекомендації', `${g('candidate_endorsements_count')}; більше 3 +0,07`, g('candidate_endorsements_count') > 3 ? 0.07 : 0])
  rows.push(['Середній бал', `${n(g('candidate_gpa'), 1)}; більше 85 +0,05`, g('candidate_gpa') > 85 ? 0.05 : 0])
  rows.push(['Рейтинг університету', `${g('candidate_university_rank')}; місце до 20 +0,05`, g('candidate_university_rank') < 20 ? 0.05 : 0])
  rows.push(['Коміти на GitHub', `${g('candidate_github_commits')}; більше 50 +0,03`, g('candidate_github_commits') > 50 ? 0.03 : 0])
  rows.push(['Англійська', `рівень ${g('candidate_english_level')} (1 — A1 … 6 — C2); B2 і вище +0,03`, g('candidate_english_level') >= 4 ? 0.03 : 0])
  const p = Math.min(1, Math.max(0, 0.5 + rows.reduce((a, x) => a + x[2], 0)))
  return { rows, p, label: p > 0.6 ? 1 : 0 }
}

export function LabelRuleCard({ m, pair, pi, base }: Ctx) {
  const R = ruleOf(m, base, pair[1])
  const stored = m.match_score[pi]
  return (
    <div className="card mt"><h2>Звідки дані і як отримано мітку</h2>
      <p className="mt">Датасет <b>синтетичний</b>: його згенеровано скриптом <code>scripts/generate_synthetic.py</code> (seed 42) за структурою бази даних skillsdb_20, бо реальних пар «кандидат — вакансія» з відомим результатом працевлаштування немає.
        Створено 2 000 кандидатів і 1 500 вакансій з розподілами, близькими до українського ІТ-ринку (вік 20–35, середній бал ~N(75, 10), стажування ~Poisson(1,5), проєкти ~Poisson(2,5), рівні навичок 0–5, вакансії Junior / Middle / Senior з відповідними зарплатами і вимогою до досвіду).
        Потім 10 000 разів випадково вибрано кандидата і вакансію; у пари потрапили {fmt(m.candidates.length)} кандидатів і {fmt(m.vacancies.length)} вакансій.</p>
      <p className="mt">Для кожної пари правило обчислює «ймовірність» відповідності <code>match_score</code>: 0,5 плюс внески восьми чинників, обмежено [0; 1]. <b>Мітка match_label = 1, якщо match_score &gt; 0,6</b>, інакше 0. Модель не бачить ні match_score, ні правила — вона вчиться відтворювати мітку з ознак і графу.
        Пари стратифіковано за міткою поділено на навчальну (7 000), валідаційну (1 500) і тестову (1 500) вибірки; частка міток 1 у кожній — 52,5%.</p>
      <p className="mt">16 додаткових ознак кандидата у <code>person_rich_features.csv</code> (записи блокчейну, якість стажувань, оцінки, дуальна освіта) виведено зі згенерованих ознак скриптом <code>scripts/enrich_person_features.py</code> з невеликим шумом. Записи досвіду <code>candidate_experience.csv</code>, з яких рахується EES, відновлено скриптом <code>scripts/export_candidate_experience.py</code>.</p>
      <h3 className="mt">Правило мітки для вибраної пари {m.candidates[pair[0]]} і {m.vacancies[pair[1]]}</h3>
      <div className="table-wrap mt" style={{ maxHeight: 'none' }}><table className="data"><thead><tr><th>Чинник</th><th>Значення і умова</th><th>Внесок</th></tr></thead><tbody>
        <tr><td>Базове значення</td><td className="note">для кожної пари</td><td className="num">0,50</td></tr>
        {R.rows.map(([a, b, v]) => <tr key={a}><td>{a}</td><td style={{ whiteSpace: 'normal' }} className="note">{b}</td><td className="num">{v > 0 ? '+' : ''}{n(v, 2)}</td></tr>)}
        <tr><td><b>match_score</b></td><td className="note">сума, обмежена [0; 1]; у файлі {n(stored, 2)}</td><td className="num"><b>{n(R.p, 2)}</b></td></tr>
        <tr><td><b>match_label</b></td><td className="note">1, якщо match_score &gt; 0,6; у файлі {pair[2]}</td><td className="num"><b>{R.label}</b></td></tr>
      </tbody></table></div>
      {Math.abs(R.p - stored) > 1e-6 && <p className="note mt">Для цієї пари значення розходиться з файлом через округлення ознак до 4 знаків у файлі моделі (EES лежить на межі 80% вимоги). Правило відтворює мітку 9 999 пар з 10 000.</p>}
    </div>
  )
}

// ═════════════════════ Навчання: процедура ═════════════════════

// OneCycleLR(max_lr 5e-4, total_steps 200, pct_start 0.1, cos): швидкість навчання на кожній епосі
export function lrAt(ep: number) {
  const max = 5e-4, init = max / 25, fin = init / 1e4, up = 0.1 * 200 - 1, t = ep - 1
  const cos = (a: number, b: number, p: number) => b + (a - b) / 2 * (1 + Math.cos(Math.PI * p))
  return t <= up ? cos(init, max, t / up) : cos(max, fin, (t - up) / (199 - up))
}

export function TrainingProcedure({ m }: Ctx) {
  const H: [string, string, string][] = [
    ['Навчальні дані', '7 000 пар train.csv (мітки 1 — 3 673, 0 — 3 327)', 'втрату рахують лише на цих парах'],
    ['Валідація', '1 500 пар validation.csv', 'після кожної епохи; найкращий AUC-ROC зберігає контрольну точку'],
    ['Тест', '1 500 пар test.csv', 'один раз, після навчання, на найкращій контрольній точці'],
    ['Епох', `${m.max_epochs || 200}, без раннього зупинення`, 'одна епоха — один прохід по всіх 7 000 парах'],
    ['Розмір пакета', '1 024 пари', '7 кроків оптимізатора за епоху'],
    ['Оптимізатор', 'AdamW, weight decay 0,005', 'обрізання норми градієнта до 1,0'],
    ['Розклад швидкості', 'OneCycleLR: 20 епох розігріву від 2·10⁻⁵ до 5·10⁻⁴, далі косинусне спадання', 'графік нижче'],
    ['Функція втрат', 'BCEWithLogits зі згладжуванням міток ε = 0,05 і вагою позитивного класу neg/pos ≈ 0,906', 'мітка 1 → 0,975, мітка 0 → 0,025'],
    ['Dropout', '0,50 після шарів HGT 1–2 і в класифікаторі, 0,25 у другому шарі класифікатора', 'вимикається під час оцінки'],
    ['Маскування ознак', '25% ознак person і vacancy на вході HGT обнуляються випадково на кожному кроці', 'гілка вихідних ознак класифікатора бачить ознаки без маски'],
    ['Вимикання ребер', '10% ребер кожного типу випадково прибираються на кожну епоху', 'граф для валідації і тесту повний'],
    ['Модель', `hidden 128, 4 голови, 3 шари HGTConv, ${fmt(m.n_params)} параметрів`, `seed ${m.seed}`],
    ['Обладнання і час', `CPU, ${fmt(m.train_seconds ?? 0)} с (≈ ${Math.round((m.train_seconds ?? 0) / 60)} хв), 51–72 с на епоху`, 'скрипт webapp/train_v9.py'],
  ]
  const lr = (m.history ?? []).map(e => ({ epoch: e.epoch, lr: +(lrAt(e.epoch) * 1e4).toFixed(4), train_loss: e.train_loss, val_loss: e.val_loss }))
  return (
    <>
      <div className="card"><h2>Як навчалась модель</h2>
        <p className="mt">Навчання <b>трансдуктивне</b>: граф будується один раз з усіх 10 000 пар (кандидати і вакансії валідаційної і тестової вибірок теж є вузлами), але мітки в граф не потрапляють — вони є лише цільовими значеннями для навчальних пар. Числові ознаки стандартизовано за середнім і стандартним відхиленням навчальної вибірки.</p>
        <h3 className="mt">Що відбувається за одну епоху</h3>
        <ol className="steps-ol mt">
          <li>З графу випадково прибирається 10% ребер кожного типу (лише для цієї епохи).</li>
          <li>7 000 навчальних пар перемішуються і діляться на 7 пакетів по 1 024 пари.</li>
          <li>Для кожного пакета: 25% ознак кандидатів і вакансій на вході HGT обнуляються; вхідні проєкції і три шари HGTConv обчислюють вектори всіх вузлів графу; для пар пакета беруться вектори кандидата і вакансії, до них додаються вихідні ознаки, класифікатор дає логіт.</li>
          <li>Рахується BCE зі згладженими мітками; зворотне поширення, обрізання градієнта до норми 1,0, крок AdamW.</li>
          <li>Після 7 кроків модель оцінюється на 1 500 валідаційних парах на повному графі без маскування і dropout: втрата і AUC-ROC.</li>
          <li>Якщо валідаційний AUC-ROC найкращий за всі епохи, ваги зберігаються в <code>models/gat/gat_schema_v9_webapp.pth</code>.</li>
          <li>Розклад OneCycleLR змінює швидкість навчання на наступну епоху.</li>
        </ol>
        <p className="mt">Після 200 епох завантажується найкраща контрольна точка (епоха {m.best_epoch}, валідаційний AUC-ROC {n(m.val_auc, 4)}) і один раз оцінюється на тестових парах. Ці ваги вивантажено у файл моделі сайту.</p>
        <div className="table-wrap mt" style={{ maxHeight: 'none' }}><table className="data"><thead><tr><th>Параметр</th><th>Значення</th><th>Примітка</th></tr></thead>
          <tbody>{H.map(([a, b, c]) => <tr key={a}><td><b>{a}</b></td><td style={{ whiteSpace: 'normal' }}>{b}</td><td style={{ whiteSpace: 'normal' }} className="note">{c}</td></tr>)}</tbody></table></div>
      </div>
      {lr.length > 0 && <div className="grid g2 mt">
        <div className="card"><h2>Швидкість навчання, ×10⁻⁴</h2>
          <ResponsiveContainer width="100%" height={240}><LineChart data={lr} margin={{ left: 0, right: 16, top: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" /><XAxis dataKey="epoch" /><YAxis /><Tooltip />
            <Line dataKey="lr" name="lr ×10⁻⁴" stroke="var(--c3)" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div>
        <div className="card"><h2>Функція втрат</h2>
          <ResponsiveContainer width="100%" height={240}><LineChart data={lr} margin={{ left: 0, right: 16, top: 8 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" /><XAxis dataKey="epoch" /><YAxis domain={[0.3, 0.7]} /><Tooltip /><Legend />
            <Line dataKey="train_loss" name="навчальна" stroke="var(--c1)" dot={false} strokeWidth={2} />
            <Line dataKey="val_loss" name="валідаційна" stroke="var(--c2)" dot={false} strokeWidth={2} /></LineChart></ResponsiveContainer></div>
      </div>}
    </>
  )
}
