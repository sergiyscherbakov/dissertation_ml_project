/* eslint-disable @typescript-eslint/no-explicit-any */
// Графова модель HGT у браузері: відповідь навченої моделі для нової пари кандидат — вакансія.
// Ваги і стани графу вивантажує webapp/export_hgt.py. Нова пара стає новим вузлом-записом з ребрами до вузла
// кандидата (новий вузол), вузла вакансії, вузлів значень і k найближчих записів навчального графу. Стан графу
// навколо береться готовим з hgt.bin, три шари уваги для нового запису і нового кандидата рахуються повністю.
// Формули повторюють torch_geometric.nn.HGTConv і модель у webapp/backend/pipeline.py.

type Lin = { w: number[][]; b: number[] }
interface Rel { k: number[][][]; v: number[][][]; p: number[] }
interface Layer { kqv: Record<string, Lin>; out: Record<string, Lin>; skip: Record<string, number>; rel: Record<string, Rel> }
interface EncCol { col: string; how: 'num' | 'onehot' | 'freq'; out: string[]; cats?: string[]; freq?: Record<string, number> }
export interface HgtMeta {
  model: string; metrics: Record<string, number>; best_epoch: number; params: number; hidden: number; heads: number; dim: number; knn: number
  records: number; train_pairs: number; test_pairs: number; node_types: string[]; edge_types: string[]
  proj: Record<string, Lin>; x_dim: Record<string, number>; layers: Layer[]; head: [Lin, Lin]
  encode: { columns: EncCol[]; names: string[]; mu: number[]; sd: number[]; ees_mu: number; ees_sd: number; fill: Record<string, number | string> }
  entities: Record<string, string[]>; record_links: Record<string, number[]>; record_labels: { y: number[] }
  knn_index: { scale: number[]; mean: number[]; pca: number[][]; prefilter: number }
  bin: Record<string, { offset: number; dtype: string; shape: number[] }>
}

// Щільна форма ваг: Float64Array, рядок на вихід
interface DLin { w: Float64Array; b: Float64Array; out: number; inp: number }
interface DRel { k: Float64Array[]; v: Float64Array[]; p: Float64Array }
interface DLayer { kqv: Record<string, DLin>; out: Record<string, DLin>; skip: Record<string, number>; rel: Record<string, DRel> }

export interface Hgt {
  meta: HgtMeta
  proj: Record<string, DLin>; layers: DLayer[]; head: [DLin, DLin]
  h: Record<string, Float32Array>[]    // стан вузлів кожного типу на вході шару 0, 1, 2
  xq: Int8Array; xp: Float32Array; pca: Float64Array; mean: Float64Array; scale: Float64Array
  dimX: number; nodeIndex: Record<string, Map<string, number>>
}

const dl = (l: Lin): DLin => ({ w: Float64Array.from(l.w.flat()), b: Float64Array.from(l.b), out: l.w.length, inp: l.w[0].length })

function f16(buf: ArrayBuffer, off: number, n: number): Float32Array {
  const u = new Uint16Array(buf, off, n), out = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff
    out[i] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15)
  }
  return out
}

export function buildHgt(meta: HgtMeta, buf: ArrayBuffer): Hgt {
  const arr = (name: string): any => {
    const b = meta.bin[name], n = b.shape.reduce((a, c) => a * c, 1)
    if (b.dtype === 'float16') return f16(buf, b.offset, n)
    if (b.dtype === 'float32') return new Float32Array(buf, b.offset, n)
    if (b.dtype === 'int8') return new Int8Array(buf, b.offset, n)
    throw new Error(`невідомий тип ${b.dtype}`)
  }
  const h = [0, 1, 2].map(li => Object.fromEntries(meta.node_types.map(nt => [nt, arr(`h${li}.${nt}`) as Float32Array])))
  const layers = meta.layers.map(L => ({
    kqv: Object.fromEntries(Object.entries(L.kqv).map(([k, v]) => [k, dl(v)])),
    out: Object.fromEntries(Object.entries(L.out).map(([k, v]) => [k, dl(v)])),
    skip: L.skip,
    rel: Object.fromEntries(Object.entries(L.rel).map(([k, r]) => [k, { k: r.k.map(m => Float64Array.from(m.flat())), v: r.v.map(m => Float64Array.from(m.flat())), p: Float64Array.from(r.p) }])),
  }))
  const nodeIndex = Object.fromEntries(Object.entries(meta.entities).map(([nt, names]) => [nt, new Map(names.map((n, i) => [n, i]))]))
  return {
    meta, h, layers, nodeIndex,
    proj: Object.fromEntries(Object.entries(meta.proj).map(([k, v]) => [k, dl(v)])),
    head: [dl(meta.head[0]), dl(meta.head[1])],
    xq: arr('xq'), xp: arr('xp'), dimX: meta.bin.xq.shape[1],
    pca: Float64Array.from(meta.knn_index.pca.flat()), mean: Float64Array.from(meta.knn_index.mean), scale: Float64Array.from(meta.knn_index.scale),
  }
}

export async function loadHgt(base: string): Promise<Hgt> {
  const [meta, buf] = await Promise.all([
    fetch(new URL('data/hgt.json', base), { cache: 'no-cache' }).then(r => { if (!r.ok) throw new Error('Графова модель недоступна'); return r.json() }),
    fetch(new URL('data/hgt.bin', base), { cache: 'no-cache' }).then(r => { if (!r.ok) throw new Error('Графова модель недоступна'); return r.arrayBuffer() }),
  ])
  return buildHgt(meta, buf)
}

// ───── кодування пари в ознаки запису, як стадія encode конвеєра ─────

const pyStr = (v: any) => (typeof v === 'number' && Number.isInteger(v) ? `${v}.0` : String(v))

export function encodePair(meta: HgtMeta, raw: Record<string, any>, ees: number): Float32Array {
  const e = meta.encode, x = new Float32Array(e.names.length)
  let j = 0
  for (const c of e.columns) {
    let v = raw[c.col]
    if (v === undefined || v === null || (typeof v === 'number' && Number.isNaN(v))) v = c.col in e.fill ? e.fill[c.col] : undefined
    if (c.how === 'num') x[j++] = v === undefined ? 0 : Number(v)
    else if (c.how === 'onehot') { const s = v === undefined ? null : String(v), p = v === undefined ? null : pyStr(v); for (const cat of c.cats!) x[j++] = cat === s || cat === p ? 1 : 0 }
    else x[j++] = v === undefined ? 0 : c.freq![String(v)] ?? c.freq![pyStr(v)] ?? 0
  }
  for (let i = 0; i < j; i++) x[i] = (x[i] - e.mu[i]) / e.sd[i]
  x[j] = (ees - e.ees_mu) / e.ees_sd
  return x
}

// ───── найближчі записи графу: відбір за PCA, точний перерахунок за ознаками ─────

export function nearest(m: Hgt, x: Float32Array, k: number): { idx: number[]; dist: number[] } {
  const D = m.dimX, P = m.pca.length / D, n = m.meta.records, pre = Math.min(m.meta.knn_index.prefilter, n)
  const xp = new Float64Array(P)
  for (let p = 0; p < P; p++) { let s = 0; for (let d = 0; d < D; d++) s += (x[d] - m.mean[d]) * m.pca[p * D + d]; xp[p] = s }
  const bi = new Int32Array(pre).fill(-1), bd = new Float64Array(pre).fill(Infinity)
  let worst = Infinity, wi = 0
  for (let r = 0; r < n; r++) {
    let s = 0
    const o = r * P
    for (let p = 0; p < P && s < worst; p++) { const t = m.xp[o + p] - xp[p]; s += t * t }
    if (s < worst || bi[wi] < 0) {
      bi[wi] = r; bd[wi] = s
      worst = -1
      for (let i = 0; i < pre; i++) if (bd[i] > worst) { worst = bd[i]; wi = i }
    }
  }
  const cand: [number, number][] = []
  for (let i = 0; i < pre; i++) {
    const r = bi[i]
    if (r < 0) continue
    let s = 0
    for (let d = 0; d < D; d++) { const t = m.xq[r * D + d] * m.scale[d] - x[d]; s += t * t }
    cand.push([s, r])
  }
  cand.sort((a, b) => a[0] - b[0])
  const top = cand.slice(0, k)
  return { idx: top.map(c => c[1]), dist: top.map(c => Math.sqrt(c[0])) }
}

// ───── шар HGT ─────

function apply(l: DLin, x: ArrayLike<number>, off = 0, out = new Float64Array(l.out)): Float64Array {
  for (let o = 0; o < l.out; o++) { let s = l.b[o]; const r = o * l.inp; for (let i = 0; i < l.inp; i++) s += l.w[r + i] * x[off + i]; out[o] = s }
  return out
}
function erf(x: number) {
  const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a)
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a))
}
const gelu = (v: number) => 0.5 * v * (1 + erf(v / Math.SQRT2))
const relu = (a: Float64Array) => { for (let i = 0; i < a.length; i++) if (a[i] < 0) a[i] = 0; return a }

// новий стан вузла типу nt зі стану h і вхідних ребер [тип ребра, стан джерела, тип джерела]
function update(m: Hgt, L: DLayer, nt: string, h: Float64Array, inc: [string, ArrayLike<number>, string, number][]) {
  const F = m.meta.hidden, H = m.meta.heads, D = m.meta.dim
  const q = apply(L.kqv[nt], h).subarray(F, 2 * F)
  const E = inc.length
  const logits = new Float64Array(E * H), vv = new Float64Array(E * F)
  inc.forEach(([et, src, st, off], e) => {
    const kqv = apply(L.kqv[st], src, off), R = L.rel[et]
    for (let hh = 0; hh < H; hh++) {
      let dot = 0
      for (let j = 0; j < D; j++) {
        let kj = 0, vj = 0
        for (let i = 0; i < D; i++) { kj += kqv[hh * D + i] * R.k[hh][i * D + j]; vj += kqv[2 * F + hh * D + i] * R.v[hh][i * D + j] }
        dot += kj * q[hh * D + j]
        vv[e * F + hh * D + j] = vj
      }
      logits[e * H + hh] = (dot * R.p[hh]) / Math.sqrt(D)
    }
  })
  const alpha = new Float64Array(E * H), o = new Float64Array(F)
  for (let hh = 0; hh < H; hh++) {
    let mx = -Infinity
    for (let e = 0; e < E; e++) mx = Math.max(mx, logits[e * H + hh])
    let s = 0
    for (let e = 0; e < E; e++) { alpha[e * H + hh] = Math.exp(logits[e * H + hh] - mx); s += alpha[e * H + hh] }
    for (let e = 0; e < E; e++) { alpha[e * H + hh] /= s; for (let j = 0; j < D; j++) o[hh * D + j] += alpha[e * H + hh] * vv[e * F + hh * D + j] }
  }
  for (let i = 0; i < F; i++) o[i] = gelu(o[i])
  const a = apply(L.out[nt], o), sk = 1 / (1 + Math.exp(-L.skip[nt]))
  for (let i = 0; i < F; i++) a[i] = sk * a[i] + (1 - sk) * h[i]
  const att = new Float64Array(E)
  for (let e = 0; e < E; e++) { let s = 0; for (let hh = 0; hh < H; hh++) s += alpha[e * H + hh]; att[e] = s / H }
  return { h: relu(a), att }
}

export interface PairLinks { nodes: Record<string, number> }   // тип вузла → індекс наявного вузла або −1 (новий вузол)
export interface HgtResult { p: number; logit: number; neighbors: { idx: number[]; dist: number[] }; att: { edge: string; node: string; w: number; rec?: number }[][] }

// записи-сусіди (knn) можна передати готовими, інакше шукаються тут
export function scorePair(m: Hgt, x: Float32Array, links: PairLinks, nb?: { idx: number[]; dist: number[] }): HgtResult {
  const F = m.meta.hidden
  const others = m.meta.node_types.filter(t => t !== 'record')
  const neighbors = nb || nearest(m, x, m.meta.knn)
  let hr = relu(apply(m.proj.record, x))
  const fresh: Record<string, Float64Array> = {}
  for (const nt of others) if (links.nodes[nt] < 0) fresh[nt] = relu(apply(m.proj[nt], new Float64Array(m.meta.x_dim[nt])))
  const att: HgtResult['att'] = []
  m.layers.forEach((L, li) => {
    const S = m.h[li]
    const inc: [string, ArrayLike<number>, string, number][] = []
    const lab: { edge: string; node: string; rec?: number }[] = []
    for (const nt of others) {
      const i = links.nodes[nt]
      inc.push([`${nt}__rev_has__record`, i < 0 ? fresh[nt] : S[nt], nt, i < 0 ? 0 : i * F])
      lab.push({ edge: `${nt}__rev_has__record`, node: nt })
    }
    for (const r of neighbors.idx) { inc.push(['record__similar__record', S.record, 'record', r * F]); lab.push({ edge: 'record__similar__record', node: 'record', rec: r }) }
    const upd = update(m, L, 'record', hr, inc)
    // нові вузли отримують одне ребро — від нового запису
    const next: Record<string, Float64Array> = {}
    for (const nt of Object.keys(fresh)) next[nt] = update(m, L, nt, fresh[nt], [[`record__has__${nt}`, hr, 'record', 0]]).h
    Object.assign(fresh, next)
    hr = upd.h
    att.push(lab.map((l, e) => ({ ...l, w: upd.att[e] })))
  })
  const z = new Float64Array(F + x.length)
  z.set(hr); z.set(x, F)
  const a = apply(m.head[0], z)
  for (let i = 0; i < a.length; i++) a[i] = gelu(a[i])
  const logit = apply(m.head[1], a)[0]
  return { p: 1 / (1 + Math.exp(-logit)), logit, neighbors, att }
}

// ───── для перевірки: наявний запис графу, обчислений тим самим кодом з його справжніми сусідами ─────
export function linksOfRecord(m: Hgt, r: number): PairLinks {
  return { nodes: Object.fromEntries(m.meta.node_types.filter(t => t !== 'record').map(nt => [nt, m.meta.record_links[nt][r]])) }
}
export function recordX(m: Hgt, r: number): Float32Array {
  const D = m.dimX, x = new Float32Array(D)
  for (let d = 0; d < D; d++) x[d] = m.xq[r * D + d] * m.scale[d]
  return x
}
