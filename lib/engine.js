// The live loop: replay a scenario tick by tick, wake the diagnoser, guard the answer.
// Pure JS so it runs in Node (server.js, recorder) and in the browser (website replay).
import { buildScenario, CLASSES, ACTIONS, costPerMinute, RANKS, NODES, GPUS } from './sim.js';
import { ClusterState, tripwires } from './signals.js';
import { buildBundle, guard, rules } from './core.js';

export const DEMOS = {
  gpu_fell_off_bus: { seed: 11, distractor: 'xid63' },
  ib_link_down: { seed: 5, distractor: 'warm_gpu' },
  thermal_straggler: { seed: 7, distractor: 'nccl_retry' },
  bad_data_shard: { seed: 4, distractor: 'xid63' },
  oom_after_config_change: { seed: 9, distractor: 'warm_gpu' },
  storage_hang: { seed: 2, distractor: 'xid63' },
  row_remap_pending: { seed: 3, distractor: null },
  healthy: { seed: 8, distractor: 'xid63' },
};

export function demoList() {
  return Object.keys(DEMOS).map((k) => ({ kind: k, label: CLASSES[k].label }));
}

const sleep = (ms) => new Promise((res) => setTimeout(res, ms));

/**
 * @param {object} o
 * @param {string} o.kind
 * @param {number} o.tickMs
 * @param {(type:string, data:object)=>void} o.send
 * @param {null|((fresh:Array)=>Promise<object>)} o.watchFn   null = no watcher
 * @param {null|((bundle:object)=>Promise<object>)} o.diagnoseFn  null = rule book only
 * @param {object} [o.models]
 * @param {string} [o.mode]  'live' | 'replay' | 'rules'
 */
export function createRun(o) {
  const preset = DEMOS[o.kind] || { seed: 1 };
  const sc = buildScenario({ kind: o.kind, seed: preset.seed, distractor: preset.distractor, ticks: 30, failTick: 6 });
  const state = new ClusterState(sc.meta);
  const r = {
    sc,
    state,
    tick: 0,
    failStartedAt: null,
    diagnosing: false,
    seenTrips: new Set(),
    allTrips: new Set(),
    diagnosis: null,
    approved: false,
    stopped: false,
    timer: null,
  };
  const send = o.send;

  send('reset', {
    kind: o.kind,
    label: CLASSES[o.kind].label,
    job: sc.meta.job,
    ranks: RANKS,
    nodes: NODES,
    gpus: GPUS,
    costPerMin: costPerMinute(),
    checkpoints: sc.meta.checkpoints,
    tickSeconds: sc.meta.tickSeconds,
    models: o.models,
    mode: o.mode,
  });

  function nodeStatus() {
    const p = state.perfSummary();
    return { silent: p.silent_nodes, slow: p.slow_gpus.map((s) => s.node), slowGpus: p.slow_gpus.map((s) => [s.node, s.gpu]), flagged: r.diagnosis?.d?.node || null };
  }

  async function step() {
    if (r.stopped || r.tick >= sc.ticks.length) {
      if (r.tick >= sc.ticks.length) clearInterval(r.timer);
      return;
    }
    const k = r.tick++;
    const lines = sc.ticks[k];
    const fresh = state.ingest(k, lines);
    const trips = tripwires(fresh);
    const slowdown = state.slowdown();
    const stalled = state.stalledTicks() >= 1;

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
      nodes: nodeStatus(),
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
    if (!wake && o.watchFn && fresh.length) {
      try {
        const w = await o.watchFn(fresh, k);
        if (w) {
          watchNote = w;
          send('watch', { tick: k, ...w });
          if (w.abnormal) wake = true;
        }
      } catch (e) {
        send('watch', { tick: k, error: String(e.message).slice(0, 120) });
      }
    }
    if (!wake || r.stopped || r.diagnosis || r.diagnosing) return;
    for (const t of r.allTrips) r.seenTrips.add(t);
    if (stalled) r.seenTrips.add('stall');
    if (slowdown > 1.08) r.seenTrips.add('slow');
    r.diagnosing = true;
    send('diagnosing', { tick: k, why: newTrips.join(', ') || watchNote?.why || (newStall ? 'job stopped stepping' : `step time +${Math.round((slowdown - 1) * 100)}%`) });
    // Let one more tick of logs land (10 s of cluster time), like an engineer glancing twice.
    await sleep(o.tickMs + 50);
    if (r.stopped) return;
    const bundle = buildBundle(state, sc.meta);
    const t0 = Date.now();
    let result;
    if (o.diagnoseFn) {
      try {
        const out = await o.diagnoseFn(bundle);
        result = { source: out.source || (o.mode === 'replay' ? 'recorded' : 'model'), d: out.d, ms: out.ms, model: out.model, tokens: out.tokens };
      } catch (e) {
        // Model unavailable: fall back to the rule book, clearly marked, never silent.
        result = { source: 'rules-fallback', d: rules(state, sc.meta), ms: Date.now() - t0, error: String(e.message).slice(0, 160) };
      }
    } else {
      result = { source: 'rules-only', d: rules(state, sc.meta), ms: Date.now() - t0, error: 'No model connected' };
    }
    if (r.stopped) return;
    const g = result.d ? guard(result.d, bundle, sc.meta) : { ok: false, needsHuman: true, issues: ['No diagnosis'], evidence: [] };
    r.diagnosing = false;
    // "No action" never ends the watch: note it, keep watching, re-check on any new signal.
    if (result.d?.action === 'monitor_only' && g.ok) {
      send('note', { ...result, guard: g, classLabel: CLASSES[result.d?.class]?.label || result.d?.class, actionText: ACTIONS[result.d?.action] });
      return;
    }
    r.diagnosis = { ...result, guard: g };
    send('diagnosis', {
      ...result,
      guard: g,
      actionText: ACTIONS[result.d?.action] || result.d?.action,
      classLabel: CLASSES[result.d?.class]?.label || result.d?.class,
      truth: sc.label, // shown only in the "answer key" drawer, for honesty in demos
    });
  }

  r.stop = () => {
    clearInterval(r.timer);
    r.stopped = true;
  };
  r.approve = () => {
    if (!r.diagnosis) return { error: 'nothing to approve' };
    if (!r.diagnosis.guard?.ok) return { error: 'Guard blocked this action. A human must review it first.' };
    r.approved = true;
    r.stop();
    send('approved', { action: r.diagnosis.d.action, node: r.diagnosis.d.node, resume_step: r.diagnosis.d.resume_step });
    return { ok: true };
  };
  r.bundle = () => buildBundle(state, sc.meta);
  r.timer = setInterval(step, o.tickMs);
  step();
  return r;
}

function sampleLines(all, fresh) {
  // The UI shows a readable slice of the flood: every non-routine line plus a few routine ones.
  const set = new Set(fresh);
  const routine = all.filter((l) => !set.has(l));
  const pick = [];
  for (let i = 0; i < 14 && routine.length; i++) pick.push(routine[Math.floor((i * routine.length) / 14)]);
  return [...pick.map((l) => ({ ...l, routine: true })), ...fresh.map((l) => ({ ...l, routine: false }))].sort((a, b) => a.t - b.t);
}
