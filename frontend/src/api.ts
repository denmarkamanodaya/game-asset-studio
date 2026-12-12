export type Asset = {
  id: string; name: string | null; asset_type: string; user_prompt: string; prompt: string; seed: number;
  cfg: number; steps: number; sampler: string; grid_w: number; grid_h: number; palette: string; colors: number;
  raw_path: string; pixel_path: string; preview_path: string; saved: number;
  timings: Record<string, number | string>; extra: Record<string, unknown>;
}
export type Config = {
  asset_types: Record<string, { label: string; grid: number; colors: number; remove_bg: boolean }>;
  samplers: string[]; palettes: string[]; grids: number[]; model: string; backends: Record<string, boolean>;
}
async function j<T>(r: Promise<Response>): Promise<T> {
  const res = await r
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`)
  return res.json()
}
const post = (u: string, body: unknown) =>
  fetch(u, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
export const api = {
  config: () => j<Config>(fetch('/api/config')),
  health: () => j<{ ok: boolean; model_loaded: boolean; load_seconds: number | null }>(fetch('/api/health')),
  generate: (b: unknown) => j<{ prompt: string; info: { gen_ms: number; peak_vram_gib: number; backend: string; triton_rpc_ms?: number }; results: Asset[] }>(post('/api/generate', b)),
  reprocess: (id: string, b: unknown) => j<Asset>(post(`/api/assets/${id}/reprocess`, b)),
  save: (id: string, name?: string) => j<Asset>(post(`/api/assets/${id}/save`, { name })),
  library: () => j<Asset[]>(fetch('/api/library')),
  exportSheet: (b: unknown) => j<{ png: string; json: string; frames: unknown[] }>(post('/api/export', b)),
}
export const file = (p: string, bust = '') => `/files/${p}${bust ? `?v=${bust}` : ''}`
