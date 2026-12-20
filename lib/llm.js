// Tiny Fireworks client (OpenAI-compatible). No dependencies.
// Every call is logged to a ledger: which model Nexus picked, latency, tokens.
import { readFileSync, existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';

const BASE = process.env.FIREWORKS_BASE_URL || 'https://api.fireworks.ai/inference/v1';

function loadKey() {
  if (process.env.FIREWORKS_API_KEY) return process.env.FIREWORKS_API_KEY.trim();
  const f = process.env.FUSE_KEY_FILE || join(homedir(), '.secrets', 'fireworks.txt');
  if (existsSync(f)) return readFileSync(f, 'utf8').trim();
  return null;
}

export const KEY = loadKey();
export const MODELS = {
  watch: process.env.FUSE_WATCH_MODEL || 'auto',
  diagnose: process.env.FUSE_DIAG_MODEL || 'auto',
  raceFast: process.env.FUSE_RACE_FAST || 'deepseek-v4p1-flash-1214-ultrafast',
  raceStd: process.env.FUSE_RACE_STD || 'deepseek-v4p1-flash-1214',
};

export const ledger = [];

export async function chat({ role, model, system, user, maxTokens = 600, timeoutMs = 12000, json = true, effort = process.env.FUSE_REASONING || 'low' }) {
  if (!KEY) throw new Error('No Fireworks key. Set FIREWORKS_API_KEY or put it in ~/.secrets/fireworks.txt');
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const started = performance.now();
  let res;
  try {
    res = await fetch(`${BASE}/chat/completions`, {
      method: 'POST',
      signal: ctrl.signal,
      headers: { Authorization: `Bearer ${KEY}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        temperature: 0,
        ...(effort && effort !== 'none' ? { reasoning_effort: effort } : {}),
        max_tokens: maxTokens,
        ...(json ? { response_format: { type: 'json_object' } } : {}),
        messages: [
          { role: 'system', content: system },
          { role: 'user', content: user },
        ],
      }),
    });
  } finally {
    clearTimeout(timer);
  }
  const ms = Math.round(performance.now() - started);
  if (!res.ok) {
    const body = (await res.text()).slice(0, 300);
    ledger.push({ role, asked: model, model: null, ms, ok: false, error: `${res.status}` });
    throw new Error(`Fireworks ${res.status}: ${body}`);
  }
  const data = await res.json();
  const text = data.choices?.[0]?.message?.content ?? '';
  const entry = {
    role,
    asked: model,
    model: data.model || model,
    ms,
    ok: true,
    in: data.usage?.prompt_tokens ?? 0,
    out: data.usage?.completion_tokens ?? 0,
    at: Date.now(),
  };
  ledger.push(entry);
  if (ledger.length > 500) ledger.shift();
  return { text, json: json ? safeJson(text) : null, ...entry };
}

export function safeJson(text) {
  try {
    return JSON.parse(text);
  } catch {
    const m = text.match(/\{[\s\S]*\}/);
    if (m) {
      try {
        return JSON.parse(m[0]);
      } catch {
        /* fallthrough */
      }
    }
    return null;
  }
}
