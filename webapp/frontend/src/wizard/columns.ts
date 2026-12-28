// Стовпці вхідних файлів моделі v9 (data/processed/tabular): що означає стовпець і куди він іде в графі.
// Джерела: scripts/generate_synthetic.py, scripts/enrich_person_features.py, scripts/train_gat_hetero_v9.py.

export type Role = 'key' | 'person' | 'vacancy' | 'edge' | 'label'
export const ROLE: Record<Role, string> = {
  key: 'ключ вузла', person: 'ознака person', vacancy: 'ознака vacancy', edge: 'ребро', label: 'мітка',
}
export interface Col { name: string; ua: string; role: Role; how: string; file: 'pairs' | 'rich' }

const skill = (side: 'candidate' | 'vacancy', s: string): Col => side === 'candidate'
  ? { name: `candidate_skill_${s}`, ua: `рівень навички ${s}, від 0 до 5`, role: 'edge', how: `рівень > 0 → ребро person → skill «${s}» (has_skill)`, file: 'pairs' }
  : { name: `vacancy_skill_${s}`, ua: `вакансія вимагає ${s}, 0 або 1`, role: 'edge', how: `1 → ребро vacancy → skill «${s}» (requires_skill)`, file: 'pairs' }

export const COLUMNS: Col[] = [
  { name: 'candidate_id', ua: 'ідентифікатор кандидата', role: 'key', how: 'неповторні значення → вузли person (1 984)', file: 'pairs' },
  { name: 'candidate_age', ua: 'вік, років', role: 'person', how: 'z-оцінка у векторі person', file: 'pairs' },
  { name: 'candidate_education_level', ua: 'освітній рівень: 1 бакалавр, 2 магістр', role: 'person', how: 'ознака person і ребро person → specialty (studied)', file: 'pairs' },
  { name: 'candidate_gpa', ua: 'середній бал, від 60 до 100', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_university_rank', ua: 'рейтинг закладу освіти, від 1 до 100', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_years_experience', ua: 'стаж роботи, років', role: 'person', how: 'ознака person і ребро person → job_position (targets_position)', file: 'pairs' },
  { name: 'candidate_ees_score', ua: 'метрика EES, років еквівалента стажу', role: 'person', how: 'z-оцінка, формула (4.1)', file: 'pairs' },
  { name: 'candidate_internships_count', ua: 'кількість стажувань', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_projects_count', ua: 'кількість проєктів', role: 'person', how: 'ознака person і ребро person → product Software', file: 'pairs' },
  { name: 'candidate_endorsements_count', ua: 'кількість рекомендацій', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_blockchain_verified', ua: 'записи підтверджено блокчейном TEBI, 0 або 1', role: 'person', how: 'ознака person і ребра до specialty 121 та product Educational', file: 'pairs' },
  { name: 'candidate_tokens_earned', ua: 'зароблені токени', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_github_stars', ua: 'зірки GitHub', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_github_commits', ua: 'коміти GitHub', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_publications_count', ua: 'кількість публікацій', role: 'person', how: 'z-оцінка', file: 'pairs' },
  { name: 'candidate_skills_count', ua: 'загальна кількість навичок', role: 'person', how: 'z-оцінка', file: 'pairs' },
  ...['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker', 'Git', 'React'].map(s => skill('candidate', s)),
  { name: 'candidate_english_level', ua: 'рівень англійської, 1 A1 … 6 C2', role: 'person', how: 'ознака person і ребро person → language English', file: 'pairs' },
  { name: 'vacancy_id', ua: 'ідентифікатор вакансії', role: 'key', how: 'неповторні значення → вузли vacancy (1 499)', file: 'pairs' },
  { name: 'vacancy_position_level', ua: 'рівень посади: 1 Junior, 2 Middle, 3 Senior', role: 'vacancy', how: 'ознака vacancy і ребро vacancy → job_position (has_position)', file: 'pairs' },
  { name: 'vacancy_salary_min', ua: 'мінімальна зарплата, грн', role: 'vacancy', how: 'z-оцінка', file: 'pairs' },
  { name: 'vacancy_salary_max', ua: 'максимальна зарплата, грн', role: 'vacancy', how: 'z-оцінка', file: 'pairs' },
  { name: 'vacancy_required_experience', ua: 'потрібний досвід, років', role: 'vacancy', how: 'z-оцінка', file: 'pairs' },
  { name: 'vacancy_company_size', ua: 'розмір компанії: 1 мала, 2 середня, 3 велика', role: 'vacancy', how: 'ознака vacancy; з типом визначає вузол org (posted_by)', file: 'pairs' },
  { name: 'vacancy_company_type', ua: 'тип компанії: 1 продуктова, 2 аутсорсинг, 3 сервісна', role: 'vacancy', how: 'ознака vacancy; з розміром визначає вузол org (posted_by)', file: 'pairs' },
  { name: 'vacancy_remote_allowed', ua: 'віддалена робота, 0 або 1', role: 'vacancy', how: 'z-оцінка', file: 'pairs' },
  { name: 'vacancy_skills_count', ua: 'кількість потрібних навичок', role: 'vacancy', how: 'z-оцінка', file: 'pairs' },
  ...['Python', 'Java', 'JavaScript', 'SQL', 'ML', 'Docker'].map(s => skill('vacancy', s)),
  { name: 'match_label', ua: 'відповідність: 1 підходить, 0 ні', role: 'label', how: 'ціль навчання', file: 'pairs' },
  { name: 'match_score', ua: 'ймовірність відповідності за правилом генерації', role: 'label', how: 'з неї отримано match_label, до моделі не подається', file: 'pairs' },
  { name: 'bc_credential_count', ua: 'підтверджені в блокчейні документи', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'bc_skill_verified_count', ua: 'навички, підтверджені в блокчейні', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'bc_diploma_hash', ua: 'хеш диплома в блокчейні, 0 або 1', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'bc_internship_hash', ua: 'хеш стажування в блокчейні, 0 або 1', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'intern_business_count', ua: 'стажування в бізнес-організаціях', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'intern_avg_duration', ua: 'середня тривалість стажування, міс.', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'intern_has_sector_mentor', ua: 'галузевий ментор, 0 або 1', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'intern_project_completed', ua: 'проєкти, завершені на стажуванні', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'grade_avg_specialty', ua: 'середній бал за спеціальністю', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'grade_practical_avg', ua: 'середній бал за практичними дисциплінами', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'grade_top_quartile_ratio', ua: 'частка оцінок у верхньому квартилі', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'grade_course_count', ua: 'кількість курсів', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'dual_edu_participated', ua: 'участь у дуальній освіті, 0 або 1', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'dual_edu_project_count', ua: 'проєкти дуальної освіти', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'specialty_accredited', ua: 'спеціальність акредитована, 0 або 1', role: 'person', how: 'z-оцінка', file: 'rich' },
  { name: 'ro_approved_credentials', ua: 'документи, підтверджені регулятором', role: 'person', how: 'z-оцінка', file: 'rich' },
]

export const NODE_UA: Record<string, string> = {
  person: 'кандидат', vacancy: 'вакансія', skill: 'навичка', skill_category: 'категорія навичок', org: 'організація',
  language: 'мова', country: 'країна', specialty: 'спеціальність', job_position: 'посада', product: 'продукт',
}

// Значення з дисертації v1.28 (таблиці 4.6, 4.8, текст про 5 запусків)
export const DISSERTATION = {
  table48: { auc_roc: 0.9262, f1: 0.8604, accuracy: 0.8547, precision: 0.8671, recall: 0.8539, best_epoch: 161, params: 2866451 },
  seeds: { mean: 0.9282, sd: 0.0015, min: 0.9262, max: 0.9297 },
  versions: [
    ['v0 Baseline GAT', 0.5147, 0.688, 3], ['v1 Hetero GAT', 0.8193, 0.7234, 3], ['v2 HGTConv', 0.9164, 0.8428, 10],
    ['v3 Full Schema', 0.9093, 0.8355, 10], ['v7 Hybrid Clf', 0.9156, 0.8422, 10], ['v8 Tighter Reg', 0.9217, 0.8553, 10],
    ['v9 Compact', 0.9262, 0.8604, 10],
  ] as [string, number, number, number][],
}

// Довідники графу v9 (scripts/train_gat_hetero_v9.py): категорія кожної навички, ієрархія категорій,
// категорії, які покриває спеціальність, і склад векторів ознак довідникових вузлів
export const SKILL_TO_CAT = [1, 1, 1, 1, 1, 4, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 6, 6, 5, 7, 7, 8, 11, 10, 9, 9, 12, 12, 12, 0, 1]
export const CAT_PARENT: [number, number][] = [[0, 1], [0, 2], [0, 3], [0, 4], [5, 6], [5, 7], [5, 8], [9, 10], [9, 11]]
export const CAT_ROOTS = [0, 5, 9, 12, 13, 14]
export const SPEC_COVERS: Record<number, number[]> = { 0: [1, 3], 1: [1, 2, 3], 2: [1, 0], 3: [2, 5], 4: [2, 0], 5: [3, 0], 6: [0, 13] }

export const NODE_INFO: Record<string, { from: string; vec: string; edges: string }> = {
  person: { from: 'неповторні candidate_id у 10 000 парах трьох файлів', vec: '32 стандартизовані ознаки, крок «Вхід»', edges: 'has_skill, worked_at, speaks, from_country, studied, targets_position, contributes_to' },
  vacancy: { from: 'неповторні vacancy_id у 10 000 парах', vec: '8 стандартизованих ознак vacancy_*', edges: 'requires_skill, posted_by, has_position' },
  skill: { from: 'довідник навичок, таблиця skill бази даних (37 записів) і навички Docker та Git зі стовпців candidate_skill_*', vec: 'навчальний вектор Embedding розмірності 128, вхідних ознак немає', edges: 'has_skill від person (8 стовпців candidate_skill_*), requires_skill від vacancy (6 стовпців vacancy_skill_*), in_category до категорії' },
  skill_category: { from: 'довідник категорій, таблиця skill_category бази даних (15 записів)', vec: '16 чисел, 15 позицій one-hot і ознака кореневої категорії', edges: 'in_category від кожної навички (skill.CategoryID), parent_of між категоріями (9), covers від спеціальності (15)' },
  org: { from: 'поєднання vacancy_company_type × vacancy_company_size, що трапляються в парах (9)', vec: '6 чисел з типу і розміру компанії, стандартизовані', edges: 'posted_by від вакансії, worked_at від кандидатів її пар, based_in, accredits, produces' },
  language: { from: 'довідник мов (10)', vec: '10 позицій one-hot', edges: 'speaks, Ukrainian для кожного кандидата, English якщо candidate_english_level > 0' },
  country: { from: 'довідник країн (10)', vec: '12 чисел, 10 позицій one-hot, належність до ЄС, ознака України', edges: 'from_country від кожного кандидата до UA, based_in від організацій' },
  specialty: { from: 'спеціальності 113, 121, 122, 123, 124, 126, 151', vec: '11 чисел, 7 позицій one-hot, 3 рівні освіти, коефіцієнт кредитів', edges: 'studied за candidate_education_level і записом у блокчейні, accredits від організацій, covers до категорій' },
  job_position: { from: 'посади Junior, Middle, Senior, Lead, Manager, Director', vec: '8 чисел, 6 позицій one-hot і 2 межі зарплати', edges: 'has_position за vacancy_position_level (1 Junior, 2 Middle, 3 Senior), targets_position за досвідом кандидата (до 2, 5, 9 років і більше)' },
  product: { from: 'типи продуктів Software, Educational, Service', vec: '5 чисел, 3 позиції one-hot, бюджет, розмір команди', edges: 'contributes_to (проєкти > 0 до Software, запис у блокчейні до Educational), produces від організацій' },
}

// Назви позицій векторів ознак довідникових вузлів і правило, за яким задано значення (build_hetero_graph_v9)
export const NODE_FEATS: Record<string, { cols: (names: Record<string, string[]>) => string[]; rule: string }> = {
  skill_category: { cols: n => [...n.skill_category, 'коренева'], rule: '15 позицій one-hot (1 на позиції своєї категорії) і ознака кореневої категорії, 1 для IT, Business, SoftSkills, Design, Engineering, NaturalSciences.' },
  language: { cols: n => n.language, rule: '10 позицій one-hot, 1 на позиції своєї мови.' },
  country: { cols: n => [...n.country, 'ЄС', 'Україна'], rule: '10 позицій one-hot, ознака належності до ЄС (PL, DE, FR, NL, CZ, RO, SK) і ознака України.' },
  specialty: { cols: n => [...n.specialty.map(x => x.split(' ')[0]), 'бакалавр', 'магістр', 'PhD', 'кредити'], rule: '7 позицій one-hot, рівень освіти (бакалавр для 121, 122, 123, магістр для 124, 126, PhD для 113) і коефіцієнт кредитів 0,8 для спеціальностей 121 … 126 та 0,6 для 113 і 151, задані в коді побудови графу.' },
  job_position: { cols: n => [...n.job_position, 'зарплата від', 'зарплата до'], rule: '6 позицій one-hot і межі зарплати посади, поділені на 250 000 (Junior 25 000 … 40 000, Middle 50 000 … 80 000, Senior 90 000 … 150 000, Lead 120 000 … 200 000, Manager 80 000 … 130 000, Director 150 000 … 250 000 грн).' },
  product: { cols: n => [...n.product, 'бюджет', 'команда'], rule: '3 позиції one-hot, відносний бюджет і розмір команди, задані в коді побудови графу (Software 0,5 і 0,6, Educational 1,0 і 0,8, Service 0,3 і 0,4).' },
  org: { cols: () => ['тип ÷ 2', 'розмір', 'продуктова', 'аутсорсинг', 'сервісна', 'аутсорсинг, повтор'], rule: 'Тип компанії (1 продуктова, 2 аутсорсинг, 3 сервісна) переведено в номер 0, 1, 2, з нього і з розміру компанії (1 мала, 2 середня, 3 велика) обчислено 6 чисел, після чого кожен стовпець стандартизовано за 9 організаціями, тому значення від’ємні й додатні. Шосте число в коді побудови графу повторює ознаку аутсорсингу.' },
}

// Групи 32 ознак кандидата в порядку PERSON_BASE_COLS (scripts/train_gat_hetero_v9.py)
export const PERSON_GROUPS: [string, number][] = [
  ['Профіль', 16], ['Блокчейн-записи TEBI', 4], ['Стажування в бізнесі', 4], ['Успішність', 4], ['Дуальна освіта', 2], ['Акредитація і регулятор', 2],
]
export const VECTOR_TYPES = ['person', 'vacancy', 'skill', 'skill_category', 'country', 'specialty', 'language', 'job_position', 'org', 'product']
