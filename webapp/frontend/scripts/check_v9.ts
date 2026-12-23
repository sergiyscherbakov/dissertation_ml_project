// Перевірка браузерного розрахунку v9 проти PyTorch: node scripts/check_v9.ts [шлях до v9.json]
import { readFileSync } from 'node:fs'
import { candOf, eesOf, neighbors, score, type V9 } from '../src/wizard/v9.ts'

const path = process.argv[2] || new URL('../../static_data/v9.json', import.meta.url)
const m: V9 = JSON.parse(readFileSync(path, 'utf8'))
let worst = 0, edgeBad = 0, eesWorst = 0
m.candidates.forEach((_, ci) => {
  const c = candOf(m, ci), g = (n: string) => c.raw[m.person_cols.indexOf(n)]
  eesWorst = Math.max(eesWorst, Math.abs(eesOf(c.exp, g('candidate_endorsements_count'), m.cand_skill_cols.filter((_, i) => c.skills[i] > 0)).value - g('candidate_ees_score')))
})
console.log('EES із записів досвіду, найбільша розбіжність', eesWorst.toExponential(2))
for (let i = 0; i < m.pairs.length; i += 37) {
  const [ci, vi, , p] = m.pairs[i]
  const c = candOf(m, ci)
  // ребра, виведені з ознак за правилами графу, мають збігтися з ребрами графу
  const nb = neighbors(m, c)
  for (const et of m.person_in_edges) {
    const real = m.inc_person[ci].filter(e => m.edge_types[e[0]] === et).map(e => e[1]).sort().join(',')
    if ([...nb[et]].sort().join(',') !== real) { edgeBad++; if (edgeBad < 5) console.log('ребра', m.candidates[ci], et, nb[et], real) }
  }
  worst = Math.max(worst, Math.abs(score(m, c, vi).p - p))
}
console.log('пар перевірено', Math.ceil(m.pairs.length / 37), 'найбільша різниця ймовірності', worst.toExponential(2), 'розбіжних наборів ребер', edgeBad)
if (worst > 2e-4 || edgeBad || eesWorst > 1e-3) process.exit(1)
