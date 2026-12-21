// Fuse core: watch -> diagnose -> guard.
import { chat, MODELS } from './llm.js';
import { WATCH_SYSTEM, DIAG_SYSTEM } from './prompts.js';
import { buildBundle, guard, rules, score } from './core.js';

export { buildBundle, guard, rules, score };

export async function watch(freshLines, model = MODELS.watch) {
  const body = freshLines.slice(-60).map((l) => `${l.node} ${l.src}: ${l.text}`).join('\n') || '(no non-routine lines)';
  const r = await chat({ role: 'watch', model, system: WATCH_SYSTEM, user: body, maxTokens: 400, timeoutMs: 8000 });
  return { abnormal: !!r.json?.abnormal, why: r.json?.why || '', ms: r.ms, model: r.model, tokens: r.in + r.out };
}

export async function diagnose(bundle, model = MODELS.diagnose) {
  let r = await chat({ role: 'diagnose', model, system: DIAG_SYSTEM, user: bundle.text, maxTokens: 2500, timeoutMs: 30000 });
  let ms = r.ms;
  let tin = r.in;
  let tout = r.out;
  if (!r.json || !r.json.class) {
    // Empty or broken reply (e.g. reasoning used the whole budget): retry once, no reasoning.
    r = await chat({ role: 'diagnose-retry', model, system: DIAG_SYSTEM, user: bundle.text, maxTokens: 1200, timeoutMs: 20000, effort: 'none' });
    ms += r.ms;
    tin += r.in;
    tout += r.out;
  }
  return { d: r.json, raw: r.text, ms, model: r.model, tokens: { in: tin, out: tout } };
}

