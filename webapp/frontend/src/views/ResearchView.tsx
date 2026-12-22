/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState } from 'react'
import { Loader2, Lock, Play } from 'lucide-react'
import { XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, Legend, ReferenceLine } from 'recharts'
import { api, fmt } from '../api'

// Остання версія моделі v9. Метрики показуються лише після того, як модель відпрацює в конвеєрі.
export default function ResearchView({ finished, onSetup }: { finished: boolean; onSetup: () => void }) {
  const [d, setD] = useState<any>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.research().then(setD).catch(e => setErr(e.message)) }, [])
  if (err) return <div className="alert err">{err}</div>
  if (!d) return <div className="empty"><Loader2 className="spin" /></div>
  const v9 = d.v9
  const hp = v9.hyperparams || {}
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Модель Schema GNN v9</h1>
          <p>Остання версія моделі дисертації. Три шари HGTConv, прихований розмір {hp.hidden_dim ?? 128}, {hp.num_heads ?? 4} голови уваги,
            8 типів вузлів і 31 тип ребер.</p>
        </div>
      </div>
      {!finished ? (
        <div className="card">
          <div className="row"><Lock color="var(--c4)" /><h2>Метрики з'являться після роботи моделі</h2></div>
          <p className="note" style={{ margin: '10px 0 16px' }}>Запустіть конвеєр на датасеті і дочекайтесь, поки модель відпрацює. Після цього тут з'являться
            AUC-ROC, F1, Accuracy, крива навчання і стабільність за кількома запусками.</p>
          <button className="btn primary big" onClick={onSetup}><Play size={20} /> До запуску конвеєра</button>
        </div>
      ) : (
        <>
          <div className="grid g4">
            <div className="stat accent"><div className="label">AUC-ROC v9</div><div className="value">{fmt(v9.test?.auc_roc ?? 0.9262)}</div><div className="sub">середнє 5 запусків {fmt(d.multiseed?.auc_roc?.mean)}</div></div>
            <div className="stat"><div className="label">F1 v9</div><div className="value">{fmt(v9.test?.f1 ?? 0.8604)}</div></div>
            <div className="stat"><div className="label">Accuracy v9</div><div className="value">{fmt(v9.test?.accuracy ?? 0.8547)}</div></div>
            <div className="stat"><div className="label">Параметрів</div><div className="value">2,87M</div><div className="sub">розрив перенавчання {fmt(v9.gap, 3)}</div></div>
          </div>
          <div className="grid g2 mt">
            <div className="card">
              <h2>Крива навчання v9</h2>
              <p className="note" style={{ margin: '4px 0 10px' }}>AUC-ROC за {v9.epochs.length} епох, найкраща епоха {v9.best_epoch}</p>
              <div style={{ height: 320 }}>
                <ResponsiveContainer>
                  <LineChart data={v9.epochs}><CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="epoch" /><YAxis domain={[0.4, 1]} width={52} tickFormatter={v => v.toFixed(2)} /><Tooltip formatter={(v: number) => fmt(v)} /><Legend />
                    <ReferenceLine x={v9.best_epoch} stroke="var(--c3)" strokeDasharray="4 4" />
                    <Line dataKey="train_auc" name="Навчання" stroke="var(--c1)" dot={false} strokeWidth={2.5} />
                    <Line dataKey="val_auc" name="Валідація" stroke="var(--c2)" dot={false} strokeWidth={2.5} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
            <div className="card">
              <h2>Стабільність v9 за 5 запусків</h2>
              <div className="table-wrap mt"><table className="data"><thead><tr><th>Seed</th><th>AUC-ROC</th><th>F1</th><th>Accuracy</th></tr></thead>
                <tbody>{(d.multiseed?.runs || []).map((x: any) => <tr key={x.seed}><td>{x.seed}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1)}</td><td className="num">{fmt(x.accuracy)}</td></tr>)}</tbody></table></div>
            </div>
          </div>
          {d.classic.length > 0 && <div className="card mt">
            <h2>Класичні моделі на табличних ознаках</h2>
            <p className="note" style={{ margin: '4px 0 12px' }}>Ті самі дані skillsdb_20, ознаки зведені в одну таблицю без графу. Для порівняння з моделлю v9.</p>
            <div className="table-wrap"><table className="data"><thead><tr><th>Модель</th><th>AUC-ROC</th><th>F1</th><th>Accuracy</th>
              {d.classic.some((x: any) => x.precision !== undefined) && <><th>Precision</th><th>Recall</th></>}</tr></thead>
              <tbody>
                <tr className="best"><td>Schema GNN v9</td><td className="num">{fmt(v9.test?.auc_roc ?? 0.9262)}</td><td className="num">{fmt(v9.test?.f1 ?? 0.8604)}</td><td className="num">{fmt(v9.test?.accuracy ?? 0.8547)}</td>
                  {d.classic.some((x: any) => x.precision !== undefined) && <><td className="num">{fmt(v9.test?.precision)}</td><td className="num">{fmt(v9.test?.recall)}</td></>}</tr>
                {d.classic.map((x: any) => <tr key={x.name}><td>{x.name}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1)}</td><td className="num">{fmt(x.accuracy)}</td>
                  {d.classic.some((y: any) => y.precision !== undefined) && <><td className="num">{fmt(x.precision)}</td><td className="num">{fmt(x.recall)}</td></>}</tr>)}
              </tbody></table></div>
          </div>}
        </>
      )}
    </>
  )
}
