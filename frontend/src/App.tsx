import { useEffect, useState } from 'react'
import { api, file, png, type Asset, type Config, type Enhanced } from './api'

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
        <span className="status">{cfg?.model} · {cfg && `${cfg.settings.vram_gib ?? '?'} GB GPU, ${cfg.settings.vram_profile} VRAM profile`} · {status}</span>
      </header>
      {cfg && (tab === 'generate' ? <Generate cfg={cfg} /> : <Library />)}
    </>
  )
}

function Generate({ cfg }: { cfg: Config }) {
  const [assetType, setAssetType] = useState('sprite')
  const [prompt, setPrompt] = useState('fire mage')
  const [negative, setNegative] = useState('')
  const [seed, setSeed] = useState(-1)
  const [steps, setSteps] = useState(30)
  const [cfgScale, setCfgScale] = useState(7)
  const [sampler, setSampler] = useState('dpmpp_2m_karras')
  const [batch, setBatch] = useState(4)
  const [size, setSize] = useState<[number, number]>(cfg.asset_types.sprite.size)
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
  const [useLlm, setUseLlm] = useState(cfg.llm)
  const [temperature, setTemperature] = useState(0.7)
  const [topP, setTopP] = useState(0.9)
  const [wantCard, setWantCard] = useState(true)
  const [enh, setEnh] = useState<Enhanced | null>(null)
  const [lora, setLora] = useState(cfg.loras.includes(cfg.default_lora) ? cfg.default_lora : '')
  const [loraScale, setLoraScale] = useState(cfg.default_lora_scale)

  const t = cfg.asset_types[assetType]
  const pickType = (k: string) => {
    const a = cfg.asset_types[k]
    setAssetType(k); setColors(a.colors); setRemoveBg(a.remove_bg); setSize(a.size)
  }
  const pixelOpts = { size, palette, colors, remove_bg: removeBg, outline, bg_tolerance: tol }

  async function doEnhance(subject: string): Promise<Enhanced> {
    const e = await api.enhance({ subject, asset_type: assetType, temperature, top_p: topP, item_card: wantCard })
    setEnh(e); setPrompt(e.prompt); setNegative(e.negative)
    return e
  }
  const [bibleMsg, setBibleMsg] = useState('')
  async function reindex() {
    setBusy(true); setErr('')
    try { const r = await api.reindexBible(); setBibleMsg(`Game bible re-indexed: ${r.chunks} entries`) } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  async function enhanceOnly() {
    setBusy(true); setErr('')
    try { await doEnhance(prompt) } catch (e) { setErr(String(e)) } finally { setBusy(false) }
  }
  async function run() {
    setBusy(true); setErr('')
    try {
      // auto-enhance a short request; a prompt that already came from the enhancer is used as-is
      let e = enh && enh.prompt === prompt ? enh : null
      if (!e && useLlm && cfg.llm) e = await doEnhance(prompt)
      const body = e ? { prompt: e.prompt, negative: e.negative, subject: e.subject, item_card: e.item_card?.card ?? null }
                     : { prompt, negative }
      if (!e) setEnh(null)
      const r = await api.generate({ ...body, asset_type: assetType, seed, steps, cfg: cfgScale, sampler, batch, backend, lora: lora || null, lora_scale: loraScale, ...pixelOpts })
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
        <fieldset className="llm" disabled={!cfg.llm}>
          <legend>LLM prompt enhancer + item card {cfg.llm ? '(Qwen3-4B NVFP4 on Triton)' : '(LLM server down)'}</legend>
          <label className="row"><input type="checkbox" checked={useLlm} onChange={e => setUseLlm(e.target.checked)} />Enhance automatically on Generate (uses the game bible)</label>
          <div className="two">
            <label title="Higher = more varied wording and item ideas">Temperature: {temperature}<input type="range" min={0} max={1.5} step={0.05} value={temperature} onChange={e => setTemperature(+e.target.value)} /></label>
            <label title="Nucleus sampling: only the most likely tokens whose probabilities add up to top-p">Top-p: {topP}<input type="range" min={0.1} max={1} step={0.05} value={topP} onChange={e => setTopP(+e.target.value)} /></label>
          </div>
          <label className="row"><input type="checkbox" checked={wantCard} onChange={e => setWantCard(e.target.checked)} />Also write an item card (JSON)</label>
          <div className="two">
            <button className="ghost" disabled={busy || !prompt.trim()} onClick={enhanceOnly}>Enhance prompt only</button>
            <button className="ghost" disabled={busy} title="Re-read data/bible/*.md after you edit your game bible" onClick={reindex}>Re-index game bible</button>
          </div>
          {bibleMsg && <div style={{ color: 'var(--dim)', fontSize: 11 }}>{bibleMsg}</div>}
        </fieldset>
        <label>Extra negative prompt<input value={negative} onChange={e => setNegative(e.target.value)} /></label>
        <div className="two">
          <label>Seed (-1 = random)<input type="number" value={seed} onChange={e => setSeed(+e.target.value)} /></label>
          <label>Batch (variations)<select value={batch} onChange={e => setBatch(+e.target.value)}>{[1, 2, 3, 4].map(n => <option key={n}>{n}</option>)}</select></label>
          <label>Steps: {steps}<input type="range" min={1} max={80} value={steps} onChange={e => setSteps(+e.target.value)} /></label>
          <label>CFG: {cfgScale}<input type="range" min={1} max={15} step={0.5} value={cfgScale} onChange={e => setCfgScale(+e.target.value)} /></label>
        </div>
        <div className="two">
          <label title="Style LoRA (PyTorch U-Net; the TensorRT engines have fixed weights)">LoRA style
            <select value={lora} onChange={e => setLora(e.target.value)}>
              <option value="">none (base SDXL)</option>
              {cfg.loras.map(l => <option key={l} value={l}>{l}</option>)}
            </select></label>
          <label>LoRA weight: {loraScale}<input type="range" min={0} max={1.5} step={0.05} value={loraScale} disabled={!lora} onChange={e => setLoraScale(+e.target.value)} /></label>
        </div>
        {lora && <div style={{ color: 'var(--dim)', fontSize: 11, marginTop: -6 }}>LoRA runs on the PyTorch U-Net (backend switches automatically).</div>}
        <label>Inference backend<select value={backend} onChange={e => setBackend(e.target.value)}>
          <option value="auto">auto (Triton FP16 if ready)</option>
          {Object.entries(cfg.backends).map(([k, ok]) => <option key={k} value={k} disabled={!ok}>{k}{ok ? '' : ' (Triton down)'}</option>)}
        </select></label>
        <label>Sampler<select value={sampler} onChange={e => setSampler(e.target.value)}>
          {cfg.samplers.map(s => <option key={s} value={s}>{SAMPLER_LABEL[s] ?? s}</option>)}</select></label>
        <hr style={{ borderColor: 'var(--line)', width: '100%' }} />
        <div className="two">
          <label title="Output size in game pixels. Recommended for a 640×360 web game (shown ×3 on 1080p): battle 64×64, boss 128×128, field 32×48, icons/tiles 32×32">Size
            <select value={size.join('x')} onChange={e => setSize(e.target.value.split('x').map(Number) as [number, number])}>
              {t.sizes.map(([w, h]) => <option key={`${w}x${h}`} value={`${w}x${h}`}>{w}×{h}{w === t.size[0] && h === t.size[1] ? ' (recommended)' : ''}</option>)}</select></label>
          <label>Palette<select value={palette} onChange={e => setPalette(e.target.value)}>
            {cfg.palettes.map(p => <option key={p}>{p}</option>)}</select></label>
          <label>Max colours: {colors}<input type="range" min={2} max={assetType === 'backdrop' ? 64 : 48} value={colors} onChange={e => setColors(+e.target.value)} /></label>
          <label>BG tolerance: {tol}<input type="range" min={0} max={128} value={tol} onChange={e => setTol(+e.target.value)} /></label>
        </div>
        <label className="row"><input type="checkbox" checked={removeBg} onChange={e => setRemoveBg(e.target.checked)} />Remove background (transparent PNG)</label>
        <label className="row"><input type="checkbox" checked={outline} onChange={e => setOutline(e.target.checked)} />Add 1 px dark outline</label>
        <button className="primary" disabled={busy || !prompt.trim()} onClick={run}>{busy ? 'Working…' : `Generate ${t.label.toLowerCase()}`}</button>
        <button className="ghost" disabled={busy || !results.length} onClick={reapply}>Re-apply pixel settings (no regenerate)</button>
        {err && <div className="err">{err}</div>}
      </aside>
      <section className="work">
        {enh && <EnhancePanel e={enh} />}
        {info && <div className="prompt">{info}</div>}
        {results.length > 0 && <div className="toolbar"><label className="row"><input type="checkbox" checked={showRaw} onChange={e => setShowRaw(e.target.checked)} />Show raw SDXL output</label></div>}
        <div className="grid">
          {results.map(a => (
            <div className="card" key={a.id}>
              <div className="checker"><img src={file(showRaw ? a.raw_path : a.preview_path, bust[a.id])} alt="" /></div>
              <div className="meta">
                <span>seed {a.seed}</span>{a.lora && <span title="LoRA@weight">{a.lora}</span>}<span>{a.grid_w}×{a.grid_h}</span><span>{String(a.extra.colors_used)} colours</span>
                {a.extra.remove_bg === true && Number(a.extra.bg_fraction) < 0.2 &&
                  <span style={{ color: '#ffb74d' }} title="Little background was removed: the image may have a frame or several subjects">⚠ check background</span>}
                <img src={file(a.pixel_path, bust[a.id])} alt="native" style={{ imageRendering: 'pixelated' }} />
                <span className="sp">
                  <a href={png(a.id)} download><button className="ghost" title="Native size, for the game engine">PNG</button></a>
                  <a href={png(a.id, 3)} download><button className="ghost" title="×3 nearest-neighbour (640×360 game on a 1080p screen)">×3</button></a>
                  <a href={png(a.id, 4)} download><button className="ghost" title="×4 nearest-neighbour">×4</button></a>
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

function EnhancePanel({ e }: { e: Enhanced }) {
  const c = e.item_card?.card
  const download = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(c, null, 2)], { type: 'application/json' }))
    const a = document.createElement('a'); a.href = url; a.download = `${(c?.name ?? 'item').toLowerCase().replace(/\W+/g, '_')}.json`; a.click()
  }
  return (
    <div className="enh">
      <div>
        <div className="sub">“{e.subject}” → bible match: <b>{e.match}</b> · LLM {e.llm.ms} ms, {e.llm.tokens_per_s} tok/s · total {e.total_ms} ms</div>
        <div className="chips">
          {e.context.map(h => <span key={h.title} className="chip" title="retrieved game-bible chunk (cosine similarity)">{h.title} {h.score.toFixed(2)}</span>)}
        </div>
        <div className="chips">
          {e.rails.map((r, i) => <span key={i} className={`chip ${r.allowed ? 'ok' : 'bad'}`}>{r.direction} rail{r.checked ? ` (${r.checked})` : ''}: {r.allowed ? 'pass' : `blocked by ${r.rail}`} · {r.ms} ms</span>)}
        </div>
      </div>
      {c && (
        <div className="itemcard">
          <div className="ic-head"><b>{c.name}</b><span>{c.rarity} {c.element} {c.type}</span></div>
          <div className="ic-stats">{Object.entries(c.stats).filter(([, v]) => v).map(([k, v]) => <span key={k}>{k.replace('_', ' ')} <b>{v}</b></span>)}</div>
          <i>{c.flavor}</i>
          <div className="ic-foot"><span>{c.price != null ? `${c.price} gil` : 'not for sale'}{e.item_card && e.item_card.attempts.length > 1 ? ` · repaired after: ${e.item_card.attempts[0].errors.join('; ')}` : ''}</span>
            <button className="ghost" onClick={download}>Card JSON</button></div>
        </div>
      )}
      {e.item_card && !c && <div className="err">Item card failed validation{e.item_card.blocked_by ? ` (blocked by ${e.item_card.blocked_by})` : ''}.</div>}
    </div>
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
            <div className="meta"><span>{a.name}</span><span>{a.asset_type}</span><span>seed {a.seed}</span>{a.lora && <span title="LoRA@weight">{a.lora}</span>}
              <span title={a.prompt}>{a.steps} st · cfg {a.cfg} · {a.sampler}</span>
              <span>{a.timings.gen_ms_per_image} ms</span></div>
          </div>
        ))}
      </div>
    </section>
  )
}
