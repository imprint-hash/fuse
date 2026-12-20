// Fuse server: replays a cluster scenario as a live log stream, runs the watcher and
// diagnoser on Fireworks (model "auto" = Nexus Auto), and pushes everything to the UI over SSE.
// Zero dependencies. Node 22+.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { buildScenario, CLASSES, ACTIONS, costPerMinute, RANKS, NODES, GPUS } from './lib/sim.js';
import { ClusterState, tripwires } from './lib/signals.js';
import { buildBundle, watch, diagnose, guard, rules } from './lib/fuse.js';
import { KEY, MODELS, ledger, chat } from './lib/llm.js';

const PORT = +process.env.PORT || 4317;
const TICK_MS = +process.env.FUSE_TICK_MS || 1000; // 1 tick (10 s of cluster time) per second = 10x replay
const PUBLIC = join(import.meta.dirname, 'public');

const clients = new Set();
let run = null;

function send(type, data) {
  const msg = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`;
  for (const res of clients) res.write(msg);
}

const DEMOS = {
  gpu_fell_off_bus: { seed: 11, distractor: 'xid63' },
  ib_link_down: { seed: 5, distractor: 'warm_gpu' },
  thermal_straggler: { seed: 7, distractor: 'nccl_retry' },
  bad_data_shard: { seed: 4, distractor: 'xid63' },
  oom_after_config_change: { seed: 9, distractor: 'warm_gpu' },
  storage_hang: { seed: 2, distractor: 'xid63' },
  row_remap_pending: { seed: 3, distractor: null },
  healthy: { seed: 8, distractor: 'xid63' },
};

function stopRun() {
  if (run) {
    clearInterval(run.timer);
    run.stopped = true;
  }
}

function startRun(kind, { rulesOnly = false } = {}) {
  stopRun();
  const preset = DEMOS[kind] || { seed: 1 };
  const sc = buildScenario({ kind, seed: preset.seed, distractor: preset.distractor, ticks: 30, failTick: 6 });
  const state = new ClusterState(sc.meta);
  const r = {
    sc,
    state,
    tick: 0,
    rulesOnly,
    failStartedAt: null, // cluster-time ms when the job started losing money
    diagnosedAt: null,
    diagnosing: false,
    seenTrips: new Set(),
    allTrips: new Set(),
    notes: 0,
    diagnosis: null,
    approved: false,
    stopped: false,
    timer: null,
  };
  run = r;
  send('reset', {
    kind,
    label: CLASSES[kind].label,
    job: sc.meta.job,
    ranks: RANKS,
    nodes: NODES,
    gpus: GPUS,
    costPerMin: costPerMinute(),
    checkpoints: sc.meta.checkpoints,
    tickSeconds: sc.meta.tickSeconds,
    models: MODELS,
    live: !!KEY && !rulesOnly,
  });
  r.timer = setInterval(() => step(r), TICK_MS);
  step(r);
}

function nodeStatus(state, diag) {
  const silent = new Set(state.perfSummary().silent_nodes);
  const slow = new Set(state.perfSummary().slow_gpus.map((s) => s.node));
  return { silent: [...silent], slow: [...slow], flagged: diag?.node || null };
}

async function step(r) {
  if (r.stopped || r.tick >= r.sc.ticks.length) {
    if (r.tick >= r.sc.ticks.length) clearInterval(r.timer);
    return;
  }
  const k = r.tick++;
  const lines = r.sc.ticks[k];
  const fresh = r.state.ingest(k, lines);
  const trips = tripwires(fresh);
  const slowdown = r.state.slowdown();
  const stalled = r.state.stalledTicks() >= 1;

  // Money: a stalled job burns the whole cluster; a slow one burns the slowdown share.
  if (r.failStartedAt === null && (stalled || slowdown > 1.08 || trips.some((t) => ['nan', 'oom', 'enospc', 'ib', 'unreachable', 'grad_spike'].includes(t)))) {
    r.failStartedAt = lines[0]?.t ?? Date.now();
  }

  send('tick', {
    tick: k,
    clusterTime: lines[0]?.t,
    total: lines.length,
    kept: fresh.length,
    sample: sampleLines(lines, fresh),
    trips,
    stalled,
    slowdown,
    nodes: nodeStatus(r.state, r.diagnosis?.d),
    burning: r.failStartedAt !== null && !r.approved,
    burnRate: stalled ? 1 : Math.max(0, slowdown - 1),
  });

  for (const t of trips) r.allTrips.add(t); // remember signals that land while we are busy
  if (r.diagnosis || r.diagnosing) return;

  // 1) Plain-code tripwires wake the diagnoser at once.
  const newTrips = [...r.allTrips].filter((t) => !r.seenTrips.has(t));
  const newStall = stalled && !r.seenTrips.has('stall');
  const newSlow = slowdown > 1.08 && !r.seenTrips.has('slow');
  let wake = newTrips.length > 0 || newStall || newSlow;
  let watchNote = null;
  // 2) The fast model reads every tick's non-routine lines for anything the tripwires miss.
  if (!wake && KEY && !r.rulesOnly && fresh.length) {
    try {
      const w = await watch(fresh);
      watchNote = w;
      send('watch', { tick: k, ...w });
      if (w.abnormal) wake = true;
    } catch (e) {
      send('watch', { tick: k, error: String(e.message).slice(0, 120) });
    }
  }
  if (!wake || r.stopped || r.diagnosis || r.diagnosing) return;
  for (const t of r.allTrips) r.seenTrips.add(t);
  if (stalled) r.seenTrips.add('stall');
  if (slowdown > 1.08) r.seenTrips.add('slow');
  r.diagnosing = true;
  send('diagnosing', { tick: k, why: trips.join(', ') || watchNote?.why || `step time +${Math.round((slowdown - 1) * 100)}%` });
  // Let one more tick of logs land (10 s of cluster time), like an engineer glancing twice.
  await new Promise((res) => setTimeout(res, TICK_MS + 50));
  if (r.stopped) return;
  const bundle = buildBundle(r.state, r.sc.meta);
  const t0 = performance.now();
  let result;
  if (KEY && !r.rulesOnly) {
    try {
      const out = await diagnose(bundle);
      result = { source: 'model', d: out.d, ms: out.ms, model: out.model, tokens: out.tokens };
    } catch (e) {
      // Model unavailable: fall back to the rule book, clearly marked, never silent.
      result = { source: 'rules-fallback', d: rules(r.state, r.sc.meta), ms: Math.round(performance.now() - t0), error: String(e.message).slice(0, 160) };
    }
  } else {
    result = { source: KEY ? 'rules-only' : 'rules-fallback', d: rules(r.state, r.sc.meta), ms: Math.round(performance.now() - t0), error: KEY ? null : 'No Fireworks key set' };
  }
  if (r.stopped) return;
  const g = result.d ? guard(result.d, bundle, r.sc.meta) : { ok: false, needsHuman: true, issues: ['No diagnosis'], evidence: [] };
  r.diagnosing = false;
  // "No action" never ends the watch: note it, keep watching, re-check on any new signal.
  if (result.d?.action === 'monitor_only' && g.ok) {
    r.notes++;
    send('note', { ...result, guard: g, classLabel: CLASSES[result.d?.class]?.label || result.d?.class, actionText: ACTIONS[result.d?.action] });
    return; // keep watching: the real failure may still be coming
  }
  r.diagnosis = result;
  r.diagnosedAt = r.sc.ticks[Math.min(r.tick, r.sc.ticks.length - 1)][0]?.t;
  send('diagnosis', {
    ...result,
    guard: g,
    actionText: ACTIONS[result.d?.action] || result.d?.action,
    classLabel: CLASSES[result.d?.class]?.label || result.d?.class,
    truth: r.sc.label, // shown only in the "answer key" drawer, for honesty in demos
    bundleLines: bundle.text.split('\n').length,
  });
}

function sampleLines(all, fresh) {
  // The UI shows a readable slice of the flood: every non-routine line plus a few routine ones.
  const routine = all.filter((l) => !fresh.includes(l));
  const pick = [];
  for (let i = 0; i < 14 && routine.length; i++) pick.push(routine[Math.floor((i * routine.length) / 14)]);
  return [...pick.map((l) => ({ ...l, routine: true })), ...fresh.map((l) => ({ ...l, routine: false }))].sort((a, b) => a.t - b.t);
}

async function race() {
  // Same diagnosis prompt, ultra-fast vs. standard, at the same time.
  if (!run) return { error: 'Start a scenario first' };
  const bundle = buildBundle(run.state, run.sc.meta);
  const go = async (model, lane) => {
    const t0 = performance.now();
    try {
      const out = await diagnose(bundle, model);
      return { lane, model: out.model, ms: out.ms, class: out.d?.class, node: out.d?.node, tokens: out.tokens };
    } catch (e) {
      return { lane, model, ms: Math.round(performance.now() - t0), error: String(e.message).slice(0, 140) };
    }
  };
  const [fast, std] = await Promise.all([go(MODELS.raceFast, 'Ultra-fast'), go(MODELS.raceStd, 'Standard')]);
  return { fast, std, costPerMin: costPerMinute() };
}

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.svg': 'image/svg+xml', '.png': 'image/png', '.json': 'application/json' };

createServer(async (req, res) => {
  const url = new URL(req.url, 'http://x');
  if (url.pathname === '/events') {
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
    res.write(`event: hello\ndata: ${JSON.stringify({ live: !!KEY, models: MODELS, scenarios: Object.keys(DEMOS).map((k) => ({ kind: k, label: CLASSES[k].label })) })}\n\n`);
    clients.add(res);
    req.on('close', () => clients.delete(res));
    return;
  }
  if (req.method === 'POST' && url.pathname === '/api/start') {
    const kind = url.searchParams.get('kind') || 'gpu_fell_off_bus';
    if (!DEMOS[kind]) return json(res, 400, { error: 'unknown scenario' });
    startRun(kind, { rulesOnly: url.searchParams.get('rules') === '1' });
    return json(res, 200, { ok: true });
  }
  if (req.method === 'POST' && url.pathname === '/api/approve') {
    if (!run?.diagnosis) return json(res, 400, { error: 'nothing to approve' });
    if (!run.diagnosis.guard?.ok && url.searchParams.get('override') !== '1') return json(res, 409, { error: 'Guard blocked this action. A human must review it first.' });
    run.approved = true;
    stopRun();
    send('approved', { action: run.diagnosis.d.action, node: run.diagnosis.d.node, resume_step: run.diagnosis.d.resume_step });
    return json(res, 200, { ok: true });
  }
  if (req.method === 'POST' && url.pathname === '/api/race') return json(res, 200, await race());
  if (url.pathname === '/api/ledger') return json(res, 200, ledger.slice(-60));
  if (url.pathname === '/api/health') return json(res, 200, { ok: true, live: !!KEY, models: MODELS });
  // static
  const file = url.pathname === '/' ? '/index.html' : url.pathname;
  if (file.includes('..')) return json(res, 400, { error: 'bad path' });
  try {
    const body = await readFile(join(PUBLIC, file));
    res.writeHead(200, { 'Content-Type': TYPES[extname(file)] || 'application/octet-stream' });
    res.end(body);
  } catch {
    json(res, 404, { error: 'not found' });
  }
}).listen(PORT, '127.0.0.1', () => {
  console.log(`Fuse on http://localhost:${PORT}  (model calls: ${KEY ? 'live via Fireworks, model ' + MODELS.diagnose : 'OFF, no key, rule book only'})`);
});

function json(res, code, obj) {
  res.writeHead(code, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify(obj));
}

export { chat };
