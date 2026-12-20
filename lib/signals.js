// Plain-code layer. Two jobs:
// 1. Drop routine lines (healthy perf, NCCL INFO, DCGM "OK") so the model reads only what matters.
// 2. Turn the per-node perf flood into a small table (who is slow, who went silent).
// This layer never decides the root cause. It only shrinks the haystack.

const ROUTINE = [
  /NCCL INFO Channel/,
  /NCCL INFO NET\/IB : Using/,
  /NCCL INFO NET\/IB : retrying .* recovered/,
  /clocks_event_reasons=None xid=0/,
  /perf: interrupt took too long/,
];

export function isRoutine(line) {
  if (line.src === 'perf') return true; // summarised separately
  if (line.src === 'train' && /^\[[^\]]+\] step \d+ \| loss \d/.test(line.text) && !/nan|inf/.test(line.text)) return true;
  if (line.src === 'data' && /opened s3:/.test(line.text)) return false; // data lineage matters for loss spikes
  return ROUTINE.some((re) => re.test(line.text));
}

// Hard tripwires: cheap regexes that wake the diagnoser immediately.
const TRIPWIRES = [
  [/NVRM: Xid/, 'xid'],
  [/Watchdog caught collective operation timeout/, 'nccl_timeout'],
  [/NCCL WARN/, 'nccl_warn'],
  [/non-finite loss|loss nan/, 'nan'],
  [/grad_norm \d{2,}\.\d+ exceeds clip/, 'grad_spike'],
  [/No space left on device/, 'enospc'],
  [/OutOfMemoryError/, 'oom'],
  [/not responding, still trying/, 'nfs'],
  [/Link down|Cable error/, 'ib'],
  [/HW_THERMAL_SLOWDOWN|HW_SLOWDOWN/, 'throttle'],
  [/fan \d+ reading 0 RPM/, 'fan'],
  [/status=UNREACHABLE|Unable to determine the device handle/, 'unreachable'],
  [/still waiting for batch/, 'data_stall'],
  [/row_remap_pending=1/, 'row_remap'],
];

export function tripwires(lines) {
  const hits = new Set();
  for (const l of lines) {
    for (const [re, name] of TRIPWIRES) {
      if (!re.test(l.text)) continue;
      // Name Xids by code so a new Xid type always wakes the diagnoser.
      const code = name === 'xid' && l.text.match(/NVRM: Xid \([^)]+\): (\d+)/);
      hits.add(code ? `xid${code[1]}` : name);
    }
  }
  return [...hits];
}

export function parsePerf(text) {
  const m = text.match(/\[perf\] (\S+) step (\d+) fwd_bwd_ms=\[([\d,]+)\] allreduce_wait_ms=(\d+)/);
  if (!m) return null;
  return { node: m[1], step: +m[2], fb: m[3].split(',').map(Number), wait: +m[4] };
}

export function parseTrain(text) {
  const m = text.match(/step (\d+) \| loss (\S+) \| grad_norm (\S+) .* step_time ([\d.]+)s/);
  if (!m) return null;
  return { step: +m[1], loss: m[2], grad: m[3], stepTime: +m[4] };
}

/** Rolling cluster state built from every line seen so far. */
export class ClusterState {
  constructor(meta) {
    this.meta = meta;
    this.lastPerf = new Map(); // node -> { tick, fb, wait }
    this.history = []; // recent non-routine lines
    this.train = []; // parsed rank-0 training lines
    this.tick = -1;
    this.totalLines = 0;
    this.droppedLines = 0;
  }

  ingest(tickIdx, lines) {
    this.tick = tickIdx;
    const fresh = [];
    for (const l of lines) {
      this.totalLines++;
      if (l.src === 'perf') {
        const p = parsePerf(l.text);
        if (p) this.lastPerf.set(p.node, { tick: tickIdx, fb: p.fb, wait: p.wait, step: p.step });
      }
      if (l.src === 'train') {
        const t = parseTrain(l.text);
        if (t) this.train.push({ tick: tickIdx, ...t });
      }
      if (isRoutine(l)) {
        this.droppedLines++;
        continue;
      }
      fresh.push(l);
      this.history.push(l);
    }
    if (this.history.length > 400) this.history = this.history.slice(-400);
    return fresh;
  }

  /** Small perf table: slow GPUs and silent nodes. */
  perfSummary() {
    const all = [];
    for (const [, v] of this.lastPerf) all.push(...v.fb);
    all.sort((a, b) => a - b);
    const median = all.length ? all[Math.floor(all.length / 2)] : 0;
    const slow = [];
    const silent = [];
    for (let n = 0; n < this.meta.nodes; n++) {
      const name = `gpu-node-${String(n).padStart(3, '0')}`;
      const v = this.lastPerf.get(name);
      if (!v || this.tick - v.tick >= 1) silent.push(name);
      if (v) v.fb.forEach((ms, g) => { if (median && ms > median * 1.12) slow.push({ node: name, gpu: g, ms, pct: Math.round((ms / median - 1) * 100) }); });
    }
    const waits = [...this.lastPerf.values()].map((v) => v.wait).sort((a, b) => a - b);
    return {
      median_fwd_bwd_ms: median,
      median_allreduce_wait_ms: waits.length ? waits[Math.floor(waits.length / 2)] : 0,
      slow_gpus: slow.slice(0, 8),
      silent_nodes: silent.length === this.meta.nodes ? ['ALL NODES (job not stepping)'] : silent.slice(0, 8),
      silent_count: silent.length,
    };
  }

  trainSummary() {
    return this.train.slice(-6).map((t) => `step ${t.step} loss ${t.loss} grad_norm ${t.grad} step_time ${t.stepTime}s`);
  }

  /** True if the job has stopped stepping (no rank-0 step line for 2+ ticks). */
  stalledTicks() {
    const last = this.train.length ? this.train[this.train.length - 1].tick : 0;
    return Math.max(0, this.tick - last);
  }

  /** Slowdown factor vs. healthy baseline, from the latest step time. */
  slowdown() {
    if (this.train.length < 2) return 1;
    const base = this.train[0].stepTime;
    const cur = this.train[this.train.length - 1].stepTime;
    return cur / base;
  }
}
