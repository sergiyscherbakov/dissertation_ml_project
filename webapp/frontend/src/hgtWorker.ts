// Web Worker: графова модель HGT рахує відповідність кандидата всім вакансіям, не гальмуючи сторінку
import { loadHgt, scorePair, type Hgt } from './hgt'

let model: Promise<Hgt> | null = null
let current = 0

export type WorkerIn =
  | { type: 'load'; base: string }
  | { type: 'score'; id: number; dim: number; x: Float32Array; nodes: Int32Array }
  | { type: 'one'; id: number; x: Float32Array; nodes: Int32Array }

self.onmessage = async (ev: MessageEvent<WorkerIn>) => {
  const msg = ev.data
  try {
    if (msg.type === 'load') {
      model = model || loadHgt(msg.base)
      const m = await model
      const meta: Record<string, unknown> = { ...m.meta }
      for (const k of ['layers', 'proj', 'head', 'knn_index', 'bin']) delete meta[k]   // ваги лишаються у воркері
      postMessage({ type: 'ready', meta })
      return
    }
    if (!model) throw new Error('модель не завантажена')
    const m = await model
    const others = m.meta.node_types.filter(t => t !== 'record')
    const links = (i: number) => ({ nodes: Object.fromEntries(others.map((nt, j) => [nt, msg.nodes[i * others.length + j]])) })
    if (msg.type === 'one') {
      postMessage({ type: 'one', id: msg.id, result: scorePair(m, msg.x, links(0)) })
      return
    }
    current = msg.id
    const n = msg.x.length / msg.dim
    const p = new Float32Array(n)
    for (let i = 0; i < n; i++) {
      p[i] = scorePair(m, msg.x.subarray(i * msg.dim, (i + 1) * msg.dim), links(i)).p
      if (i % 150 === 149) {
        postMessage({ type: 'progress', id: msg.id, done: i + 1, total: n })
        await new Promise(res => setTimeout(res, 0))
        if (current !== msg.id) return   // прийшла нова анкета — цей розрахунок уже не потрібен
      }
    }
    postMessage({ type: 'done', id: msg.id, p }, { transfer: [p.buffer] })
  } catch (e) {
    postMessage({ type: 'error', message: (e as Error).message })
  }
}
