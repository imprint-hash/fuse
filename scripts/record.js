// Records one live run of every demo scenario (real Fireworks calls through Nexus Auto)
// into public/recorded.json. The website replays these exact answers, with their real
// latency, model and token counts, so visitors can use Fuse without a key.
// Usage: node scripts/record.js
import { writeFileSync } from 'node:fs';
import { createRun, DEMOS } from '../lib/engine.js';
import { watch, diagnose } from '../lib/fuse.js';
import { KEY, MODELS, ledger } from '../lib/llm.js';

if (!KEY) throw new Error('Needs a Fireworks key');
const TICK_MS = 1000;

function recordOne(kind) {
  return new Promise((resolve) => {
    const rec = { kind, recordedAt: new Date().toISOString(), watches: {}, diagnoses: [], race: null, events: [] };
    let run;
    let done = false;
    const finish = async () => {
      if (done) return;
      done = true;
      // Race the final bundle on ultra-fast vs standard, live.
      const bundle = run.bundle();
      const go = async (model, lane) => {
        const out = await diagnose(bundle, model);
        return { lane, model: out.model, ms: out.ms, class: out.d?.class, node: out.d?.node, tokens: out.tokens };
      };
      try {
        const [fast, std] = await Promise.all([go(MODELS.raceFast, 'Ultra-fast'), go(MODELS.raceStd, 'Standard')]);
        rec.race = { fast, std };
      } catch (e) {
        rec.race = { error: String(e.message).slice(0, 120) };
      }
      run.stop();
      resolve(rec);
    };
    run = createRun({
      kind,
      tickMs: TICK_MS,
      mode: 'live',
      models: MODELS,
      send: (type, data) => {
        rec.events.push(type);
        if (type === 'diagnosis') setTimeout(finish, 200);
      },
      watchFn: async (fresh, tick) => {
        const w = await watch(fresh);
        rec.watches[tick] = w;
        return w;
      },
      diagnoseFn: async (bundle) => {
        const out = await diagnose(bundle);
        rec.diagnoses.push({ d: out.d, ms: out.ms, model: out.model, tokens: out.tokens });
        return out;
      },
    });
    // Healthy and harmless scenarios never reach a final diagnosis: stop at the end of the replay.
    setTimeout(() => finish(), (run.sc.ticks.length + 2) * TICK_MS);
  });
}

const kinds = Object.keys(DEMOS);
const all = await Promise.all(kinds.map(recordOne));
const out = { recordedAt: new Date().toISOString(), models: MODELS, scenarios: Object.fromEntries(all.map((r) => [r.kind, r])), ledger: ledger.slice(-200) };
writeFileSync(new URL('../public/recorded.json', import.meta.url), JSON.stringify(out));
for (const r of all) console.log(r.kind.padEnd(26), 'diagnoses:', r.diagnoses.map((d) => `${d.d?.class}/${d.d?.node}/${d.d?.action} ${d.ms}ms ${d.model}`).join(' | '), '| race', r.race?.fast?.ms, r.race?.std?.ms);
process.exit(0);
