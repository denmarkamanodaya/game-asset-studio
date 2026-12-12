export type Asset = {
  id: string; name: string | null; asset_type: string; user_prompt: string; prompt: string; seed: number;
  cfg: number; steps: number; sampler: string; grid_w: number; grid_h: number; palette: string; colors: number;
  lora: string | null; raw_path: string; pixel_path: string; preview_path: string; saved: number;
  timings: Record<string, number | string>; extra: Record<string, unknown>;
}
export type Config = {
  asset_types: Record<string, { label: string; size: [number, number]; sizes: [number, number][]; colors: number; remove_bg: boolean }>;
  samplers: string[]; palettes: string[]; model: string; backends: Record<string, boolean>;
  llm: boolean; loras: string[]; default_lora: string; default_lora_scale: number;
  settings: { vram_profile: string; vram_gib: number | null; use_triton: boolean; llm_enabled: boolean; llm_base_url: string; llm_model: string; guardrails: boolean };
}
export type ItemCard = {
  name: string; type: string; element: string; rarity: string; stats: Record<string, number>;
  price: number | null; flavor: string; icon_prompt?: string;
}
export type Rail = { direction: string; allowed: boolean; rail: string | null; ms: number; checked?: string }
export type Enhanced = {
  subject: string; prompt: string; negative: string; match: string; total_ms: number;
  context: { title: string; score: number }[]; rails: Rail[];
  llm: { ms: number; prompt_tokens: number; completion_tokens: number; tokens_per_s: number };
  item_card: { card: ItemCard | null; valid: boolean; attempts: { ms: number; errors: string[] }[]; blocked_by?: string } | null;
}
async function j<T>(r: Promise<Response>): Promise<T> {
  const res = await r
  if (!res.ok) {
    const txt = await res.text()
    let msg = txt
    try { const d = JSON.parse(txt).detail; msg = typeof d === 'string' ? d : `${d.message} (rail: ${d.blocked_by})` } catch { /* keep text */ }
    throw new Error(`${res.status} ${msg}`)
  }
  return res.json()
}
const post = (u: string, body: unknown) =>
  fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const api = {
  config: () => j<Config>(fetch('/api/config')),
  health: () => j<{ ok: boolean; model_loaded: boolean; load_seconds: number | null }>(fetch('/api/health')),
  generate: (b: unknown) => j<{ prompt: string; info: { gen_ms: number; peak_vram_gib: number; backend: string; triton_rpc_ms?: number }; results: Asset[] }>(post('/api/generate', b)),
  enhance: (b: unknown) => j<Enhanced>(post('/api/enhance', b)),
  reindexBible: () => j<{ chunks: number; files: string[] }>(post('/api/bible/reindex', {})),
  reprocess: (id: string, b: unknown) => j<Asset>(post(`/api/assets/${id}/reprocess`, b)),
  save: (id: string, name?: string) => j<Asset>(post(`/api/assets/${id}/save`, { name })),
  library: () => j<Asset[]>(fetch('/api/library')),
  exportSheet: (b: unknown) => j<{ png: string; json: string; frames: unknown[] }>(post('/api/export', b)),
}
export const png = (id: string, scale = 1) => `/api/assets/${id}/png?scale=${scale}`
export const file = (p: string, bust = '') => `/files/${p}${bust ? `?v=${bust}` : ''}`
