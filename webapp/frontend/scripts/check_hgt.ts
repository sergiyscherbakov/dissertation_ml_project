// Перевірка браузерного розрахунку HGT проти PyTorch: node scripts/check_hgt.ts
// Контрольні приклади пише webapp/export_hgt.py у webapp/hgt_checks.json.
import { readFileSync } from 'node:fs'
import { buildHgt, scorePair, linksOfRecord, nearest } from '../src/hgt.ts'

const dir = new URL('../../static_data/', import.meta.url)
const meta = JSON.parse(readFileSync(new URL('hgt.json', dir), 'utf8'))
const b = readFileSync(new URL('hgt.bin', dir))
const m = buildHgt(meta, b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))
const checks = JSON.parse(readFileSync(new URL('../hgt_checks.json', dir), 'utf8'))
let worst = 0, worstNew = 0
for (const c of checks) {
  const x = Float32Array.from(c.x)
  const links = linksOfRecord(m, c.record)
  const r = scorePair(m, x, links, { idx: c.nb, dist: c.nb.map(() => 0) })
  const cand = { nodes: { ...links.nodes, e_candidate_id: -1 } }
  const rn = scorePair(m, x, cand, { idx: c.nb, dist: c.nb.map(() => 0) })
  worst = Math.max(worst, Math.abs(r.p - c.p)); worstNew = Math.max(worstNew, Math.abs(rn.p - c.p_new_candidate))
  const nn = nearest(m, x, 7).idx
  console.log(`запис ${c.record}: PyTorch ${c.p.toFixed(5)}, браузер ${r.p.toFixed(5)}; новий кандидат ${c.p_new_candidate.toFixed(5)} / ${rn.p.toFixed(5)}; сусіди ${c.nb.join(',')} | пошук ${nn.join(',')}`)
}
console.log('найбільша різниця', worst.toExponential(2), 'з новим кандидатом', worstNew.toExponential(2))
const t0 = performance.now()
for (let i = 0; i < 300; i++) scorePair(m, Float32Array.from(checks[i % checks.length].x), linksOfRecord(m, checks[i % checks.length].record))
console.log('швидкість', ((performance.now() - t0) / 300).toFixed(2), 'мс на пару з пошуком сусідів')
if (worst > 2e-3 || worstNew > 2e-3) process.exit(1)
