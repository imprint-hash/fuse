// Vercel function: lets website visitors run Fuse LIVE on Fireworks without seeing the key.
// Only Fuse's own prompts are allowed (no free-form chat), output is capped, and there is a
// per-visitor and per-instance budget. When the budget runs out the site falls back to replay.
import { WATCH_SYSTEM, DIAG_SYSTEM } from '../lib/prompts.js';

const BASE = 'https://api.fireworks.ai/inference/v1/chat/completions';
const MODELS = {
  watch: 'auto',
  diagnose: 'auto',
  raceFast: 'deepseek-v4p1-flash-1214-ultrafast',
  raceStd: 'deepseek-v4p1-flash-1214',
};
const PER_IP_PER_HOUR = Number(process.env.FUSE_PER_IP || 60); // calls (one replay uses ~3-8)
const PER_INSTANCE = Number(process.env.FUSE_TOTAL || 1500);
const hits = new Map();
let total = 0;

function allow(ip) {
  const now = Date.now();
  const list = (hits.get(ip) || []).filter((t) => now - t < 3600_000);
  if (list.length >= PER_IP_PER_HOUR || total >= PER_INSTANCE) return false;
  list.push(now);
  hits.set(ip, list);
  total++;
  return true;
}

function parse(text) {
  try { return JSON.parse(text); } catch { /* fall through */ }
  const m = String(text || '').match(/\{[\s\S]*\}/);
  if (m) { try { return JSON.parse(m[0]); } catch { /* ignore */ } }
  return null;
}

async function call(model, system, user, maxTokens, effort) {
  const t0 = Date.now();
  const res = await fetch(BASE, {
    method: 'POST',
    headers: { Authorization: `Bearer ${process.env.FIREWORKS_API_KEY}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      temperature: 0,
      max_tokens: maxTokens,
      ...(effort ? { reasoning_effort: effort } : {}),
      response_format: { type: 'json_object' },
      messages: [{ role: 'system', content: system }, { role: 'user', content: user }],
    }),
    signal: AbortSignal.timeout(25000),
  });
  if (!res.ok) throw new Error(`Fireworks ${res.status}`);
  const data = await res.json();
  return {
    json: parse(data.choices?.[0]?.message?.content),
    ms: Date.now() - t0,
    model: data.model || model,
    in: data.usage?.prompt_tokens ?? 0,
    out: data.usage?.completion_tokens ?? 0,
  };
}

export default async function handler(req, res) {
  if (req.method === 'GET') {
    return res.status(200).json({ live: !!process.env.FIREWORKS_API_KEY, perIpPerHour: PER_IP_PER_HOUR });
  }
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  if (!process.env.FIREWORKS_API_KEY) return res.status(503).json({ error: 'live mode is off' });
  const ip = String(req.headers['x-forwarded-for'] || 'x').split(',')[0].trim();
  if (!allow(ip)) return res.status(429).json({ error: 'Live budget used up for now; switching to the recorded replay.' });
  const { role, text } = req.body || {};
  if (typeof text !== 'string' || text.length > 40000) return res.status(400).json({ error: 'bad input' });
  try {
    if (role === 'watch') {
      const r = await call(MODELS.watch, WATCH_SYSTEM, text, 400, 'low');
      return res.status(200).json({ abnormal: !!r.json?.abnormal, why: r.json?.why || '', ms: r.ms, model: r.model, tokens: r.in + r.out });
    }
    if (['diagnose', 'raceFast', 'raceStd'].includes(role)) {
      let r = await call(MODELS[role], DIAG_SYSTEM, text, 2500, 'low');
      let ms = r.ms;
      if (!r.json?.class) {
        const r2 = await call(MODELS[role], DIAG_SYSTEM, text, 1200, null);
        ms += r2.ms;
        r = { ...r2, in: r.in + r2.in, out: r.out + r2.out };
      }
      return res.status(200).json({ d: r.json, ms, model: r.model, tokens: { in: r.in, out: r.out } });
    }
    return res.status(400).json({ error: 'unknown role' });
  } catch (e) {
    return res.status(502).json({ error: String(e.message).slice(0, 120) });
  }
}
