// Fuse core: watch -> diagnose -> guard.
import { chat, MODELS } from './llm.js';
import { CLASSES, ACTIONS } from './sim.js';
import { buildBundle, guard, rules, score } from './core.js';

export { buildBundle, guard, rules, score };

const CLASS_LIST = Object.entries(CLASSES).map(([k, v]) => `${k}: ${v.label}`).join('\n');
const ACTION_LIST = Object.entries(ACTIONS).map(([k, v]) => `${k}: ${v}`).join('\n');

const WATCH_SYSTEM = `You watch the live logs of a 1,024-GPU training job. Routine lines were already removed.
Decide if these new lines show something that could stall, crash or slow the job, or corrupt training.
Harmless retries that recovered, normal NCCL setup and normal telemetry are NOT abnormal.
Reply with JSON only: {"abnormal": true|false, "why": "<= 12 words"}`;

const DIAG_SYSTEM = `You are Fuse, the on-call engineer for a 1,024-GPU training job (128 nodes x 8 GPUs).
Every minute the job is stuck burns money, so find the ROOT CAUSE fast and pick the safest fix.

How to reason:
- The root cause is usually the EARLIEST abnormal event, not the most frequent one. When one GPU dies, every rank's NCCL watchdog times out and peers log IB errors: those are symptoms.
- A Link down / Cable error on a node's own port is the cause; "Got completion from peer X with error 12" on other nodes points AT node X.
- If the job is still stepping and healthy, do not kill it. Xid 63 (row remap pending) needs a reset at the next maintenance, not now.
- A loss spike right after a new data shard opened points at that shard. Roll back to the last checkpoint saved BEFORE the spike and skip the shard.
- Hardware faults (Xid 79, Xid 48 double-bit ECC, Xid 74 NVLink, IB cable) need the node cordoned and swapped, not a reset. Only an Xid 119 GSP timeout is fixed by resetting the one GPU.
- Out-of-memory on many ranks right after a config change is the config, not the hardware.
- Storage errors (ENOSPC, NFS not responding) are not GPU problems: never cordon GPU nodes for them.
- If the perf table's slow_gpus names one GPU far slower than the median (and the job is slower overall), that GPU is a straggler making all 1,023 others wait. A dead fan or HW_THERMAL_SLOWDOWN on that node confirms it. Swap the node out at the next checkpoint.
- A link flap that 'recovered' is not a cause.

Known failure classes:
${CLASS_LIST}
other: none of the above

Allowed actions (pick exactly one):
${ACTION_LIST}

Reply with JSON only, this exact shape:
{"class": "<class>", "node": "<gpu-node-NNN or null>", "gpu": <0-7 or null>,
 "root_cause": "<one plain sentence a manager understands>",
 "why_not_symptoms": "<one sentence: which loud signals are only symptoms>",
 "evidence": [<up to 3 line ids, e.g. "L12">],
 "action": "<action>", "resume_step": <checkpoint step or null>, "shard": "<shard-NNNNNN or null>", "config_key": "<key or null>",
 "confidence": <0.0-1.0>}`;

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

