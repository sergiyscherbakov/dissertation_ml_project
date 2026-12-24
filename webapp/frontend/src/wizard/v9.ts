/* eslint-disable @typescript-eslint/no-explicit-any */
// Schema GNN v9 у браузері: гілка вузла person (3 шари HGTConv) і гібридний класифікатор.
// Ваги, готові ключі й значення сусідів кандидата і вектори вакансій вивантажує webapp/export_v9.py.
// Формули повторюють SchemaGNN_V9.encode / forward зі scripts/train_gat_hetero_v9.py і torch_geometric HGTConv.

type Lin = { w: number[][]; b: number[] }
type Vec = { w: number[]; b: number[] }
export interface V9 {
  model: string; seed: number; best_epoch: number; val_auc: number; n_params: number; test: Record<string, number>; hidden: number; heads: number
  schema: { nodes: { type: string; count: number; features: number; origin: string; embedding: boolean }[]
    edges: { src: string; rel: string; dst: string; count: number; reverse: boolean; table: string }[]; total_nodes: number; total_edges: number }
  edge_types: string[]; names: Record<string, string[]>; candidates: string[]; vacancies: string[]
  person_cols: string[]; vacancy_cols: string[]; person_mu: number[]; person_sd: number[]; vacancy_mu: number[]; vacancy_sd: number[]
  person_raw: number[][]; vacancy_raw: number[][]; person_skills: number[][]; vacancy_skills: number[][]
  cand_skill_cols: string[]; vac_skill_cols: string[]; skill_to_node: Record<string, number>; edu_to_specialty: Record<string, number | null>
  inc_person: [number, number, number, number, number][][]; inc_vacancy: [number, number, number, number, number][][]
  pairs: [number, number, number, number, number][]; match_score: number[]
  vacancy_emb: number[][]
  proj: { lin: Lin; norm: Vec }
  layers: { q: Lin; out: Lin; skip: number; norm: Vec; nbr: Record<string, { k: number[][]; v: number[][]; p: number[] }> }[]
  classifier: [Lin, Vec, Lin, Lin]
  person_in_edges: string[]
  history?: { epoch: number; train_auc: number; val_auc: number; train_loss: number; val_loss: number; sec?: number | null }[]
  train_seconds?: number; max_epochs?: number
  experience?: Exp[][]; node_x?: Record<string, number[][]>; org_keys?: number[][]
  params_by_block?: Record<string, number>; split?: { train: number; val: number; test: number; pos_share: number }
}

const dot = (w: number[], x: ArrayLike<number>) => { let s = 0; for (let i = 0; i < w.length; i++) s += w[i] * x[i]; return s }
const lin = (l: Lin, x: ArrayLike<number>) => l.w.map((r, o) => dot(r, x) + l.b[o])
function erf(x: number) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a)
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a))
}
export const gelu = (v: number) => 0.5 * v * (1 + erf(v / Math.SQRT2))
function layerNorm(x: number[], n: Vec) {
  const m = x.reduce((a, b) => a + b, 0) / x.length
  const v = x.reduce((a, b) => a + (b - m) ** 2, 0) / x.length
  return x.map((t, i) => ((t - m) / Math.sqrt(v + 1e-5)) * n.w[i] + n.b[i])
}
export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

// ───── кандидат: сирі ознаки → стандартизовані, ребра за правилами побудови графу ─────

// запис досвіду: [0 стажування або 1 проєкт, тривалість, місяців, давність, років] (candidate_experience.csv)
export type Exp = [number, number, number]
export interface Cand { raw: number[]; skills: number[]; orgs: number[]; exp: Exp[] }   // 32 ознаки person, 8 рівнів навичок, організації worked_at, досвід

export function candOf(m: V9, ci: number): Cand {
  const et = m.edge_types.indexOf('org__rev_worked__person')
  return { raw: [...m.person_raw[ci]], skills: [...m.person_skills[ci]], orgs: m.inc_person[ci].filter(e => e[0] === et).map(e => e[1]),
    exp: (m.experience?.[ci] || []).map(e => [...e] as Exp) }
}

// EES за utils/helpers.calculate_ees і configs/config.yaml
export const EES_CFG = { weight: [0.5, 0.3], intensity: [0.8, 0.5], endorse: { base: 1, mult: 0.5, rate: 0.3 }, decay: 0.15 }
export function eesOf(exp: Exp[], endorsements: number, skills: string[]) {
  const parts = exp.map(([t, d, ago]) => ({ t, d, ago, v: EES_CFG.weight[t] * EES_CFG.intensity[t] * Math.log(1 + d) }))
  const base = parts.reduce((a, p) => a + p.v, 0)
  const endorse = EES_CFG.endorse.base + EES_CFG.endorse.mult * (1 - Math.exp(-EES_CFG.endorse.rate * endorsements))
  const has = (xs: string[]) => xs.every(x => skills.includes(x))
  let synergy = 1
  if (has(['Python', 'Django', 'PostgreSQL'])) synergy *= 1.3
  if (has(['Python', 'TensorFlow', 'Machine Learning']) || has(['Python', 'PyTorch', 'Machine Learning'])) synergy *= 1.4
  if (has(['Solidity', 'Web3', 'Blockchain'])) synergy *= 1.5
  const recent = exp.length ? Math.min(...exp.map(e => e[2])) : 0
  const decay = exp.length ? Math.exp(-EES_CFG.decay * recent) : 1
  const bonus = base > 1.5 ? 1 + 0.2 / (1 + Math.exp(-5 * (base - 2))) : 1
  return { parts, base, endorse, synergy, recent, decay, bonus, value: Math.min(Math.max(base, 0) ** 0.8 * endorse * synergy * decay * bonus, 5) }
}

export const zPerson = (m: V9, raw: number[]) => raw.map((v, i) => (v - m.person_mu[i]) / m.person_sd[i])
export const zVacancy = (m: V9, vi: number) => m.vacancy_raw[vi].map((v, i) => (v - m.vacancy_mu[i]) / m.vacancy_sd[i])

// сусіди кандидата за тими самими правилами, що build_hetero_graph_v9
export function neighbors(m: V9, c: Cand): Record<string, number[]> {
  const col = (n: string) => c.raw[m.person_cols.indexOf(n)]
  const yrs = col('candidate_years_experience'), edu = String(Math.round(col('candidate_education_level')))
  const bc = col('candidate_blockchain_verified'), proj = col('candidate_projects_count'), eng = col('candidate_english_level')
  const spec = new Set<number>()
  const s = m.edu_to_specialty[edu]
  if (s !== null && s !== undefined) spec.add(s)
  if (bc > 0) spec.add(0)
  const prod: number[] = []
  if (proj > 0) prod.push(0)
  if (bc > 0) prod.push(1)
  return {
    skill__rev_has_skill__person: [...new Set(m.cand_skill_cols.map((k, i) => (c.skills[i] > 0 ? m.skill_to_node[k] : -1)).filter(i => i >= 0))],
    org__rev_worked__person: [...new Set(c.orgs)],
    language__spoken_by__person: eng > 0 ? [0, 1] : [0],
    country__has_citizen__person: [0],
    specialty__enrolled__person: [...spec],
    job_position__targeted_by__person: [yrs <= 2 ? 0 : yrs <= 5 ? 1 : yrs <= 9 ? 2 : 3],
    product__has_contributor__person: prod,
  }
}

export interface Att { et: string; node: number; w: number }
export interface Result { h: number[][]; att: Att[][]; pGnn: number[]; logit: number; p: number; z: number[] }

// три шари HGTConv для вузла person; skip — типи ребер, які прибрано (для пояснення «без цього зв'язку»)
export function personPath(m: V9, c: Cand, skip: Set<string> = new Set()) {
  const F = m.hidden, H = m.heads, D = F / H
  const z = zPerson(m, c.raw)
  let h = layerNorm(lin(m.proj.lin, z), m.proj.norm).map(gelu)
  const hs = [h], att: Att[][] = []
  const nb = neighbors(m, c)
  m.layers.forEach(L => {
    const q = lin(L.q, h)
    const ks: number[][] = [], vs: number[][] = [], ps: number[][] = [], lab: { et: string; node: number }[] = []
    for (const et of m.person_in_edges) {
      if (skip.has(et)) continue
      for (const n of nb[et] || []) { ks.push(L.nbr[et].k[n]); vs.push(L.nbr[et].v[n]); ps.push(L.nbr[et].p); lab.push({ et, node: n }) }
    }
    const E = ks.length, a = new Float64Array(E * H)
    for (let hh = 0; hh < H; hh++) {
      let mx = -Infinity
      for (let e = 0; e < E; e++) {
        let s = 0
        for (let j = 0; j < D; j++) s += q[hh * D + j] * ks[e][hh * D + j]
        a[e * H + hh] = (s * ps[e][hh]) / Math.sqrt(D)
        mx = Math.max(mx, a[e * H + hh])
      }
      let sum = 0
      for (let e = 0; e < E; e++) { a[e * H + hh] = Math.exp(a[e * H + hh] - mx); sum += a[e * H + hh] }
      for (let e = 0; e < E; e++) a[e * H + hh] /= sum
    }
    const agg = new Array(F).fill(0)
    for (let e = 0; e < E; e++) for (let hh = 0; hh < H; hh++) for (let j = 0; j < D; j++) agg[hh * D + j] += a[e * H + hh] * vs[e][hh * D + j]
    const o = lin(L.out, agg.map(gelu)), sk = sigmoid(L.skip)
    h = layerNorm(o.map((t, i) => sk * t + (1 - sk) * h[i] + h[i]), L.norm).map(gelu)
    hs.push(h)
    att.push(lab.map((l, e) => { let s = 0; for (let hh = 0; hh < H; hh++) s += a[e * H + hh]; return { ...l, w: s / H } }))
  })
  return { h: hs, att, z }
}

export function classify(m: V9, pGnn: number[], vi: number, zp: number[]) {
  const [l0, n1, l4, l7] = m.classifier
  const x = [...pGnn, ...m.vacancy_emb[vi], ...zp, ...zVacancy(m, vi)]
  const a = layerNorm(lin(l0, x), n1).map(gelu)
  const b = lin(l4, a).map(gelu)
  return lin(l7, b)[0]
}

export function score(m: V9, c: Cand, vi: number, skip?: Set<string>): Result {
  const r = personPath(m, c, skip)
  const pGnn = r.h[r.h.length - 1]
  const logit = classify(m, pGnn, vi, r.z)
  return { ...r, pGnn, logit, p: sigmoid(logit) }
}

export const nodeType = (et: string) => et.split('__')[0]
export const relName = (et: string) => et.split('__')[1]
// Підпис вузла: номер у графі, як у тексті дисертації (skill[0], org[0], job_position[3]).
// Навички підписано назвою стовпця даних, з якого утворено ребро (candidate_skill_* / vacancy_skill_*).
export function nodeName(m: V9, type: string, i: number) {
  if (type === 'person') return m.candidates[i]
  if (type === 'vacancy') return m.vacancies[i]
  if (type === 'skill') {
    const src = Object.entries(m.skill_to_node).find(([, n]) => n === i)?.[0]
    return `[${i}]${src ? ` ${src}` : ''}`
  }
  if (type === 'org' || type === 'specialty' || type === 'language' || type === 'country' || type === 'product') return `[${i}] ${m.names[type]?.[i] ?? ''}`
  return `[${i}]`
}
