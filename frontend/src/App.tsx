import { useEffect, useState } from 'react'
import { api, file, type Asset, type Config } from './api'

type Tab = 'generate' | 'library'

const SAMPLER_LABEL: Record<string, string> = {
  dpmpp_2m_karras: 'DPM++ 2M Karras', dpmpp_2m_sde_karras: 'DPM++ 2M SDE Karras',
  euler: 'Euler', euler_a: 'Euler Ancestral', unipc: 'UniPC', ddim: 'DDIM',
}

export default function App() {
  const [tab, setTab] = useState<Tab>('generate')
  const [cfg, setCfg] = useState<Config | null>(null)
  const [status, setStatus] = useState('')
  useEffect(() => {
    api.config().then(setCfg).catch(e => setStatus(String(e)))
    api.health().then(h => setStatus(h.model_loaded ? `model loaded (${h.load_seconds?.toFixed(0)} s)` : 'model loads on first generate'))
  }, [])
  return (
    <>
      <header>
        <h1>AI Game Asset Studio</h1>
        <nav>
          <button className={tab === 'generate' ? 'on' : ''} onClick={() => setTab('generate')}>Generate</button>
          <button className={tab === 'library' ? 'on' : ''} onClick={() => setTab('library')}>Library</button>
        </nav>
        <span className="status">{cfg?.model} · {status}</span>
      </header>
      {cfg && (tab === 'generate' ? <Generate cfg={cfg} /> : <Library />)}
    </>
  )
}

function Generate({ cfg }: { cfg: Config }) {
  const [assetType, setAssetType] = useState('sprite')
  const [prompt, setPrompt] = useState('fire mage, red robe, staff')
  const [negative, setNegative] = useState('')
  const [seed, setSeed] = useState(-1)
  const [steps, setSteps] = useState(30)
  const [cfgScale, setCfgScale] = useState(7)
  const [sampler, setSampler] = useState('dpmpp_2m_karras')
  const [batch, setBatch] = useState(4)
  const [grid, setGrid] = useState(32)
  const [palette, setPalette] = useState('adaptive')
  const [colors, setColors] = useState(cfg.asset_types.sprite.colors)
  const [removeBg, setRemoveBg] = useState(true)
  const [outline, setOutline] = useState(false)
  const [tol, setTol] = useState(48)
  const [backend, setBackend] = useState('auto')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [results, setResults] = useState<Asset[]>([])
  const [info, setInfo] = useState('')
  const [bust, setBust] = useState<Record<string, string>>({})
  const [showRaw, setShowRaw] = useState(false)

  const t = cfg.asset_types[assetType]
  const pickType = (k: string) => {
    const a = cfg.asset_types[k]
    setAssetType(k); setColors(a.colors); setRemoveBg(a.remove_bg); if (k !== 'backdrop') setGrid(a.grid)
  }
  const pixelOpts = { grid: assetType === 'backdrop' ? null : grid, palette, colors, remove_bg: removeBg, outline, bg_tolerance: tol }

  async function run() {
    setBusy(true); setErr('')
    try {
      const r = await api.generate({ prompt, asset_type: assetType, negative, seed, steps, cfg: cfgScale, sampler, batch, backend, ...pixelOpts })
      setResults(r.results)
      setInfo(`${r.info.backend} · ${r.info.gen_ms} ms for ${r.results.length} images${r.info.triton_rpc_ms ? ` (Triton U-Net ${r.info.triton_rpc_ms} ms)` : ''} · ${r.prompt}`)
    } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  async function reapply() {
    setBusy(true); setErr('')
    try {
      const out = await Promise.all(results.map(a => api.reprocess(a.id, pixelOpts)))
      setResults(out); const now = String(Date.now()); setBust(Object.fromEntries(out.map(a => [a.id, now])))
    } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  async function save(a: Asset) {
    const s = await api.save(a.id)
    setResults(rs => rs.map(r => (r.id === a.id ? s : r)))
  }

  return (
    <main>
      <aside>
        <label>Asset type
          <select value={assetType} onChange={e => pickType(e.target.value)}>
            {Object.entries(cfg.asset_types).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
          </select>
        </label>
        <label>Prompt<textarea value={prompt} onChange={e => setPrompt(e.target.value)} /></label>
        <label>Extra negative prompt<input value={negative} onChange={e => setNegative(e.target.value)} /></label>
        <div className="two">
          <label>Seed (-1 = random)<input type="number" value={seed} onChange={e => setSeed(+e.target.value)} /></label>
          <label>Batch (variations)<select value={batch} onChange={e => setBatch(+e.target.value)}>{[1, 2, 3, 4].map(n => <option key={n}>{n}</option>)}</select></label>
          <label>Steps: {steps}<input type="range" min={1} max={80} value={steps} onChange={e => setSteps(+e.target.value)} /></label>
          <label>CFG: {cfgScale}<input type="range" min={1} max={15} step={0.5} value={cfgScale} onChange={e => setCfgScale(+e.target.value)} /></label>
        </div>
        <label>Inference backend<select value={backend} onChange={e => setBackend(e.target.value)}>
          <option value="auto">auto (Triton FP16 if ready)</option>
          {Object.entries(cfg.backends).map(([k, ok]) => <option key={k} value={k} disabled={!ok}>{k}{ok ? '' : ' (Triton down)'}</option>)}
        </select></label>
        <label>Sampler<select value={sampler} onChange={e => setSampler(e.target.value)}>
          {cfg.samplers.map(s => <option key={s} value={s}>{SAMPLER_LABEL[s] ?? s}</option>)}</select></label>
        <hr style={{ borderColor: 'var(--line)', width: '100%' }} />
        <div className="two">
          <label>Grid {assetType === 'backdrop' && '(256×224)'}
            <select value={grid} disabled={assetType === 'backdrop'} onChange={e => setGrid(+e.target.value)}>
              {cfg.grids.map(g => <option key={g} value={g}>{g}×{g}</option>)}</select></label>
          <label>Palette<select value={palette} onChange={e => setPalette(e.target.value)}>
            {cfg.palettes.map(p => <option key={p}>{p}</option>)}</select></label>
          <label>Max colours: {colors}<input type="range" min={2} max={assetType === 'backdrop' ? 64 : 32} value={colors} onChange={e => setColors(+e.target.value)} /></label>
          <label>BG tolerance: {tol}<input type="range" min={0} max={128} value={tol} onChange={e => setTol(+e.target.value)} /></label>
        </div>
        <label className="row"><input type="checkbox" checked={removeBg} onChange={e => setRemoveBg(e.target.checked)} />Remove background (transparent PNG)</label>
        <label className="row"><input type="checkbox" checked={outline} onChange={e => setOutline(e.target.checked)} />Add 1 px dark outline</label>
        <button className="primary" disabled={busy || !prompt.trim()} onClick={run}>{busy ? 'Working…' : `Generate ${t.label.toLowerCase()}`}</button>
        <button className="ghost" disabled={busy || !results.length} onClick={reapply}>Re-apply pixel settings (no regenerate)</button>
        {err && <div className="err">{err}</div>}
      </aside>
      <section className="work">
        {info && <div className="prompt">{info}</div>}
        {results.length > 0 && <div className="toolbar"><label className="row"><input type="checkbox" checked={showRaw} onChange={e => setShowRaw(e.target.checked)} />Show raw SDXL output</label></div>}
        <div className="grid">
          {results.map(a => (
            <div className="card" key={a.id}>
              <div className="checker"><img src={file(showRaw ? a.raw_path : a.preview_path, bust[a.id])} alt="" /></div>
              <div className="meta">
                <span>seed {a.seed}</span><span>{a.grid_w}×{a.grid_h}</span><span>{String(a.extra.colors_used)} colours</span>
                {a.extra.remove_bg === true && Number(a.extra.bg_fraction) < 0.2 &&
                  <span style={{ color: '#ffb74d' }} title="Little background was removed: the image may have a frame or several subjects">⚠ check background</span>}
                <img src={file(a.pixel_path, bust[a.id])} alt="native" style={{ imageRendering: 'pixelated' }} />
                <span className="sp">
                  <a href={file(a.pixel_path, bust[a.id])} download><button className="ghost">PNG</button></a>
                  <button className="ghost" disabled={!!a.saved} onClick={() => save(a)}>{a.saved ? 'Saved' : 'Save'}</button>
                </span>
              </div>
            </div>
          ))}
        </div>
        {!results.length && !busy && <p style={{ color: 'var(--dim)' }}>Pick an asset type, write a prompt and press Generate. The first run loads SDXL (about 20–40 s).</p>}
      </section>
    </main>
  )
}

function Library() {
  const [items, setItems] = useState<Asset[]>([])
  const [sel, setSel] = useState<string[]>([])
  const [name, setName] = useState('party_sheet')
  const [cols, setCols] = useState(8)
  const [msg, setMsg] = useState('')
  useEffect(() => { api.library().then(setItems) }, [])
  const toggle = (id: string) => setSel(s => (s.includes(id) ? s.filter(x => x !== id) : [...s, id]))
  async function exportSheet() {
    try {
      const r = await api.exportSheet({ ids: sel, name, columns: cols })
      setMsg(`Wrote ${r.png} and ${r.json} (${r.frames.length} frames)`)
    } catch (e) { setMsg(String(e)) }
  }
  return (
    <section className="work">
      <div className="toolbar">
        <span>{items.length} saved · {sel.length} selected</span>
        <input value={name} onChange={e => setName(e.target.value)} />
        <label className="row">columns<input type="number" style={{ width: 60 }} value={cols} onChange={e => setCols(+e.target.value)} /></label>
        <button className="ghost" disabled={!sel.length} onClick={exportSheet}>Export sprite sheet + JSON</button>
        <button className="ghost" onClick={() => setSel(items.map(i => i.id))}>Select all</button>
        {msg && <span style={{ color: 'var(--dim)' }}>{msg}</span>}
      </div>
      <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))' }}>
        {items.map(a => (
          <div key={a.id} className={`card ${sel.includes(a.id) ? 'sel' : ''}`} onClick={() => toggle(a.id)} style={{ cursor: 'pointer' }}>
            <div className="checker"><img src={file(a.preview_path)} alt="" /></div>
            <div className="meta"><span>{a.name}</span><span>{a.asset_type}</span><span>seed {a.seed}</span>
              <span title={a.prompt}>{a.steps} st · cfg {a.cfg} · {a.sampler}</span>
              <span>{a.timings.gen_ms_per_image} ms</span></div>
          </div>
        ))}
      </div>
    </section>
  )
}
