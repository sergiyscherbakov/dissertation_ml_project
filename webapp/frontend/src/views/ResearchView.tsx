/* eslint-disable @typescript-eslint/no-explicit-any */
import { useEffect, useState } from 'react'
import { Loader2 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, Legend, Cell, ReferenceLine } from 'recharts'
import { api, fmt } from '../api'

export default function ResearchView() {
  const [d, setD] = useState<any>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => { api.research().then(setD).catch(e => setErr(e.message)) }, [])
  if (err) return <div className="alert err">{err}</div>
  if (!d) return <div className="empty"><Loader2 className="spin" /></div>
  const v9 = d.v9
  return (
    <>
      <div className="page-head">
        <div>
          <h1>Дослідження моделі Schema GNN</h1>
          <p>Результати експериментів дисертації на базі skillsdb_20 (52 таблиці навчально-бізнес бази даних). Фінальна модель v9 має 3 шари HGTConv,
            прихований розмір 128, 4 голови уваги, 8 типів вузлів і 31 тип ребер.</p>
        </div>
      </div>
      <div className="grid g4">
        <div className="stat accent"><div className="label">AUC-ROC v9</div><div className="value">0,9262</div><div className="sub">середнє 5 запусків {fmt(d.multiseed?.auc_roc?.mean)}</div></div>
        <div className="stat"><div className="label">F1 v9</div><div className="value">0,8604</div></div>
        <div className="stat"><div className="label">Accuracy v9</div><div className="value">0,8547</div></div>
        <div className="stat"><div className="label">Параметрів</div><div className="value">2,87M</div><div className="sub">розрив перенавчання {fmt(v9.gap, 3)}</div></div>
      </div>
      <div className="grid g2 mt">
        <div className="card">
          <h2>Версії моделі v0 до v9</h2>
          <div style={{ height: 340, marginTop: 12 }}>
            <ResponsiveContainer>
              <BarChart data={d.versions}><CartesianGrid stroke="var(--border)" strokeDasharray="3 3" /><XAxis dataKey="id" /><YAxis domain={[0.45, 1]} width={52} tickFormatter={v => v.toFixed(2)} />
                <Tooltip formatter={(v: number) => fmt(v)} labelFormatter={(l: string) => d.versions.find((x: any) => x.id === l)?.name} /><Legend />
                <Bar dataKey="auc_roc" name="AUC-ROC" radius={[5, 5, 0, 0]}>{d.versions.map((x: any) => <Cell key={x.id} fill={x.id === 'v9' ? 'var(--c3)' : 'var(--c1)'} />)}</Bar>
                <Bar dataKey="f1" name="F1" fill="var(--c2)" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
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
      </div>
      <div className="card mt">
        <h2>Таблиця версій</h2>
        <div className="table-wrap mt"><table className="data"><thead><tr><th>Версія</th><th>Назва</th><th>Архітектура</th><th>AUC-ROC</th><th>F1</th><th>Accuracy</th><th>Параметри</th></tr></thead>
          <tbody>{d.versions.map((x: any) => <tr key={x.id} className={x.id === 'v9' ? 'best' : ''}><td>{x.id}</td><td>{x.name}</td><td>{x.arch}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1, 3)}</td><td className="num">{fmt(x.accuracy, 3)}</td><td>{x.params || '—'}</td></tr>)}</tbody></table></div>
      </div>
      <div className="grid g2 mt">
        <div className="card">
          <h2>Ablation, вплив типів вузлів</h2>
          <p className="note" style={{ margin: '4px 0 12px' }}>Вилучення вузлів country і language як окремих хабів підвищило AUC-ROC</p>
          <div className="table-wrap"><table className="data"><thead><tr><th>Конфігурація</th><th>AUC-ROC</th><th>F1</th><th>Розрив</th></tr></thead>
            <tbody>{d.ablation.map((x: any) => <tr key={x.config}><td>{x.config}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1)}</td><td className="num">{fmt(x.gap)}</td></tr>)}</tbody></table></div>
        </div>
        <div className="card">
          <h2>Стабільність v9 за 5 запусків</h2>
          <div className="table-wrap mt"><table className="data"><thead><tr><th>Seed</th><th>AUC-ROC</th><th>F1</th><th>Accuracy</th></tr></thead>
            <tbody>{(d.multiseed?.runs || []).map((x: any) => <tr key={x.seed}><td>{x.seed}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1)}</td><td className="num">{fmt(x.accuracy)}</td></tr>)}</tbody></table></div>
          {d.classic.length > 0 && <><h3 style={{ margin: '18px 0 10px' }}>Класичні моделі на табличних ознаках</h3>
            <div className="table-wrap"><table className="data"><thead><tr><th>Модель</th><th>AUC-ROC</th><th>F1</th><th>Accuracy</th></tr></thead>
              <tbody>{d.classic.map((x: any) => <tr key={x.name}><td>{x.name}</td><td className="num">{fmt(x.auc_roc)}</td><td className="num">{fmt(x.f1)}</td><td className="num">{fmt(x.accuracy)}</td></tr>)}</tbody></table></div></>}
        </div>
      </div>
    </>
  )
}
