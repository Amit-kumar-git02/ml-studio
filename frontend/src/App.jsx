import { useState } from 'react'

const PAGES = ['Overview', 'Analysis', 'Features', 'Training', 'Deep learning', 'Assistant']

async function api(path, body) {
  const res = await fetch('/api/' + path, !body ? {} : body instanceof FormData ? { method: 'POST', body }
    : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
  const data = await res.json().catch(() => ({ detail: 'Server error. Check the backend terminal.' }))
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Invalid input.')
  return data
}

function Table({ rows }) {
  if (!rows?.length) return null
  const keys = Object.keys(rows[0])
  return <div className="box overflow-x-auto"><table className="w-full text-left text-sm">
    <thead><tr className="border-b-2 border-ink">{keys.map(k => <th key={k} className="p-2">{k}</th>)}</tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i} className="border-b border-slate-100">
      {keys.map(k => <td key={k} className="p-2 whitespace-nowrap">{String(r[k] ?? '')}</td>)}</tr>)}</tbody>
  </table></div>
}

const Stats = ({ items }) => <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
  {Object.entries(items).map(([k, v]) => <div key={k} className="box"><div className="text-3xl font-semibold">{v}</div><div className="text-slate-500">{k}</div></div>)}</div>

const Bars = ({ rows, label, value }) => {
  const max = Math.max(...rows.map(r => Math.abs(r[value])), 1e-9)
  return <div className="box space-y-2">{rows.map(r => <div key={r[label]} className="flex items-center gap-3 text-sm">
    <span className="w-40 truncate">{r[label]}</span>
    <div className="h-3 flex-1 rounded bg-mist"><div className="h-3 rounded bg-cobalt" style={{ width: `${Math.max(0, r[value]) / max * 100}%` }} /></div>
    <span className="w-16 text-right">{r[value]}</span></div>)}</div>
}

export default function App() {
  const [page, setPage] = useState('Overview')
  const [data, setData] = useState(null)
  const [target, setTarget] = useState('')
  const [out, setOut] = useState({})
  const [list, setList] = useState([])
  const [picked, setPicked] = useState([])
  const [layers, setLayers] = useState('64,32')
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  async function run(fn) {
    setBusy(true); setError('')
    try { await fn() } catch (e) { setError(e.message) }
    setBusy(false)
  }
  const save = (key, path, body) => run(async () => { const r = await api(path, body); setOut(o => ({ ...o, [key]: r })) })
  const upload = e => {
    const file = e.target.files[0]; if (!file) return
    const form = new FormData(); form.append('file', file)
    run(async () => { setData(await api('upload', form)); setOut({}); setTarget(''); setList([]); setPicked([]) })
  }
  const chooseTarget = t => {
    setTarget(t); setPicked([]); setList([]); setOut(o => ({ analysis: o.analysis }))
    if (t) run(async () => setList((await api('models?target=' + encodeURIComponent(t))).models))
  }
  const train = models => save('train', 'train', { target, models })
  const { analysis: a, features: f, train: t, deep: d, ask } = out
  const needsTarget = ['Features', 'Training', 'Deep learning'].includes(page)

  return <div className="min-h-screen md:flex">
    <nav className="bg-ink p-4 text-white md:w-56 md:shrink-0">
      <h1 className="mb-4 text-2xl font-extrabold">ML <span className="text-sun">Studio</span></h1>
      <div className="flex flex-wrap gap-1 md:flex-col">{PAGES.map(p => <button key={p} onClick={() => { setPage(p); setError('') }}
        className={`rounded-lg px-3 py-2 text-left ${p === page ? 'bg-cobalt' : 'hover:bg-white/10'}`}>{p}</button>)}</div>
    </nav>
    <main className="min-w-0 flex-1 space-y-5 p-6 md:p-10">
      <h2 className="text-4xl font-extrabold">{page}</h2>
      {error && <p role="alert" className="rounded-lg bg-red-100 p-3 text-red-800">{error}</p>}
      {busy && <p className="animate-pulse font-semibold text-cobalt">Working…</p>}
      {page === 'Overview' && <label className="box block border-2 border-dashed border-cobalt">
        <span className="mr-3 font-semibold">Upload a CSV file</span><input type="file" accept=".csv" onChange={upload} disabled={busy} /></label>}
      {!data ? page !== 'Overview' && <p>Upload a dataset on the Overview page first.</p> : <>
        {needsTarget && <select className="field" value={target} disabled={busy} onChange={e => chooseTarget(e.target.value)}>
          <option value="">Choose target column</option>{data.columns.map(c => <option key={c.Column}>{c.Column}</option>)}</select>}
        {page === 'Overview' && <>
          <Stats items={{ Rows: data.rows, Columns: data.cols, 'Missing cells': data.missing, 'Duplicate rows': data.duplicates }} />
          <Table rows={data.columns} /><Table rows={data.preview} /></>}
        {page === 'Analysis' && <>
          <button className="btn" disabled={busy} onClick={() => save('analysis', 'analysis')}>Analyse data</button>
          {a && <><Table rows={a.stats} /><h2 className="text-xl">Correlation</h2><Table rows={a.corr} />
            <h2 className="text-xl">K-Means clustering</h2><Table rows={a.kmeans} /></>}</>}
        {page === 'Features' && target && <>
          <button className="btn" disabled={busy} onClick={() => save('features', 'features', { target })}>Find important features</button>
          {f && <><Bars rows={f.importance} label="Feature" value="Importance" />
            <p className="box text-sm">Features after encoding: {f.engineered.join(', ')}</p></>}</>}
        {page === 'Training' && target && <>
          <button className="btn" disabled={busy} onClick={() => train([])}>Find best model automatically</button>
          <div className="box flex flex-wrap items-center gap-4">{list.map(m => <label key={m} className="flex gap-2">
            <input type="checkbox" checked={picked.includes(m)} onChange={() => setPicked(picked.includes(m) ? picked.filter(x => x !== m) : [...picked, m])} />{m}</label>)}
            <button className="btn" disabled={busy || !picked.length} onClick={() => train(picked)}>Train selected</button></div>
          {t && <><p className="box border-l-8 border-sun text-xl">Best model: <b>{t.best}</b></p><Table rows={t.board} />
            <a className="btn inline-block" href="/api/download">Download model</a></>}</>}
        {page === 'Deep learning' && target && <>
          <label className="mr-3">Neurons per layer <input className="field" value={layers} onChange={e => setLayers(e.target.value)} /></label>
          <button className="btn" disabled={busy} onClick={() => save('deep', 'deep', { target, layers: layers.split(',').map(Number).filter(n => n > 0) })}>Train neural network</button>
          {d && <><Stats items={d.scores} /><div className="box"><p>Training loss per epoch</p>
            <svg viewBox="0 0 100 40" preserveAspectRatio="none" className="h-48 w-full"><polyline fill="none" stroke="#2F4BE0" strokeWidth="2" vectorEffect="non-scaling-stroke"
              points={d.loss.map((v, i) => `${i / Math.max(d.loss.length - 1, 1) * 100},${40 - v / Math.max(...d.loss) * 38}`).join(' ')} /></svg></div></>}</>}
        {page === 'Assistant' && <>
          <div className="flex gap-2"><input className="field flex-1" placeholder="Ask about your dataset" value={question} onChange={e => setQuestion(e.target.value)} />
            <button className="btn" disabled={busy || !question} onClick={() => save('ask', 'ask', { question })}>Ask</button></div>
          {ask && <p className="box whitespace-pre-wrap">{ask.answer}</p>}</>}
      </>}
    </main>
  </div>
}
