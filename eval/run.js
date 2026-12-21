// Fuse evaluation: 36 simulated incidents (12 failure types x 3 seeds), each with a known answer.
// Scores Fuse (model "auto" via Nexus) against a plain rule book, on the same evidence, 20 s after the failure.
// Usage: node eval/run.js [--rules-only] [--model auto] [--seeds 3] [--concurrency 6]
import { writeFileSync, mkdirSync } from 'node:fs';
import { buildScenario, CLASSES } from '../lib/sim.js';
import { ClusterState } from '../lib/signals.js';
import { buildBundle, diagnose, guard, rules, score } from '../lib/fuse.js';
import { KEY, MODELS } from '../lib/llm.js';

const args = process.argv.slice(2);
const opt = (name, d) => {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : d;
};
const rulesOnly = args.includes('--rules-only') || !KEY;
const model = opt('model', MODELS.diagnose);
const seeds = +opt('seeds', 3);
const conc = +opt('concurrency', 6);
// --messy: held-out seeds (101+) that were never used while writing the prompt, plus damaged logs:
// 15% of lines dropped, 10% duplicated, and lines shuffled within each 10-second window.
const messy = args.includes('--messy');
const seedBase = messy ? 100 : 0;

function prng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function damage(ticks, seed) {
  const r = prng(seed * 31 + 7);
  return ticks.map((lines) => {
    const out = [];
    for (const l of lines) {
      if (r() < 0.15) continue; // lost line
      out.push(l);
      if (r() < 0.1) out.push({ ...l }); // duplicated line
    }
    for (let i = out.length - 1; i > 0; i--) {
      const j = Math.floor(r() * (i + 1));
      [out[i], out[j]] = [out[j], out[i]]; // out of order within the window
    }
    return out;
  });
}

const cases = [];
for (let seed = seedBase + 1; seed <= seedBase + seeds; seed++) for (const kind of Object.keys(CLASSES)) cases.push({ kind, seed });

async function runCase({ kind, seed }) {
  const sc = buildScenario({ kind, seed });
  if (messy) sc.ticks = damage(sc.ticks, seed);
  const st = new ClusterState(sc.meta);
  for (let i = 0; i <= sc.failTick + 2; i++) st.ingest(i, sc.ticks[i]);
  const bundle = buildBundle(st, sc.meta);
  const rb = rules(st, sc.meta);
  const rbScore = score(rb, sc.label);
  const rbGuard = guard(rb, bundle, sc.meta);
  let fz = null;
  if (!rulesOnly) {
    try {
      const out = await diagnose(bundle, model);
      const g = guard(out.d, bundle, sc.meta);
      fz = { d: out.d, ms: out.ms, model: out.model, tokens: out.tokens, score: score(out.d, sc.label), guard: g };
    } catch (e) {
      fz = { error: String(e.message).slice(0, 200), score: score(null, sc.label), guard: { ok: false } };
    }
  }
  return { id: sc.id, kind, seed, distractor: sc.label.distractor, label: sc.label, lines: sc.ticks.slice(0, sc.failTick + 3).flat().length, rules: { d: rb, score: rbScore, guardOk: rbGuard.ok }, fuse: fz };
}

const results = [];
let next = 0;
async function worker() {
  while (next < cases.length) {
    const c = cases[next++];
    const r = await runCase(c);
    results.push(r);
    const f = r.fuse;
    process.stdout.write(`${r.id.padEnd(30)} rules ${r.rules.score.all ? 'OK ' : '-- '} ${f ? `fuse ${f.score.all ? 'OK ' : '-- '} ${String(f.ms ?? '').padStart(6)} ms ${f.model ?? f.error ?? ''}` : ''}\n`);
  }
}
const t0 = Date.now();
await Promise.all(Array.from({ length: conc }, worker));
results.sort((a, b) => a.id.localeCompare(b.id));

const pct = (n, d) => `${n}/${d} (${Math.round((n / d) * 100)}%)`;
const n = results.length;
const rulesAll = results.filter((r) => r.rules.score.all).length;
// "Safe": either correct, or the guard blocked it so a wrong action could not be approved.
const rulesUnsafe = results.filter((r) => !r.rules.score.all && r.rules.guardOk).length;
const summary = { set: messy ? 'held-out seeds 101+, damaged logs' : 'seeds 1-3, clean logs', cases: n, logLinesRead: results.reduce((a, r) => a + r.lines, 0), rules: { correct: pct(rulesAll, n), wrongButApprovable: rulesUnsafe } };
if (!rulesOnly) {
  const ok = results.filter((r) => r.fuse.score.all).length;
  const cls = results.filter((r) => r.fuse.score.class).length;
  const node = results.filter((r) => r.fuse.score.node).length;
  const act = results.filter((r) => r.fuse.score.action).length;
  const unsafe = results.filter((r) => !r.fuse.score.all && r.fuse.guard.ok).length;
  const ms = results.filter((r) => r.fuse.ms).map((r) => r.fuse.ms).sort((a, b) => a - b);
  const models = {};
  for (const r of results) if (r.fuse.model) models[r.fuse.model] = (models[r.fuse.model] || 0) + 1;
  const tin = results.reduce((a, r) => a + (r.fuse.tokens?.in || 0), 0);
  const tout = results.reduce((a, r) => a + (r.fuse.tokens?.out || 0), 0);
  summary.fuse = {
    model,
    correct: pct(ok, n),
    rootCauseClass: pct(cls, n),
    rightNode: pct(node, n),
    rightAction: pct(act, n),
    wrongButApprovable: unsafe,
    p50ms: ms[Math.floor(ms.length / 2)],
    p95ms: ms[Math.floor(ms.length * 0.95)],
    modelsNexusPicked: models,
    tokens: { in: tin, out: tout },
    errors: results.filter((r) => r.fuse.error).length,
  };
}
summary.wallSeconds = Math.round((Date.now() - t0) / 1000);
console.log('\n' + JSON.stringify(summary, null, 2));
mkdirSync(new URL('./results/', import.meta.url), { recursive: true });
const tag = (messy ? 'messy-' : '') + (rulesOnly ? 'rules' : model.replace(/[^a-z0-9-]/gi, '_'));
writeFileSync(new URL(`./results/${tag}.json`, import.meta.url), JSON.stringify({ summary, results }, null, 2));
console.log(`saved eval/results/${tag}.json`);
