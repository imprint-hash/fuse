// Pure logic shared by the server, the eval and the browser: bundle, guard, rule book, scoring.
import { CLASSES, ACTIONS, nodeName } from './sim.js';
import { tripwires } from './signals.js';

/** Collect what the diagnoser sees. */
export function buildBundle(state, meta) {
  const lines = state.history.slice(-140);
  const ids = new Map();
  const rendered = lines.map((l, i) => {
    const id = `L${i + 1}`;
    ids.set(id, l);
    return `${id} ${l.node} ${l.src}: ${l.text}`;
  });
  const currentStep = state.train.length ? state.train[state.train.length - 1].step : meta.step0;
  const text = [
    `JOB ${meta.job}: ${meta.ranks} GPUs on ${meta.nodes} nodes. Price $${meta.pricePerGpuHr}/GPU-hour.`,
    `Saved checkpoints (steps): ${meta.checkpoints.join(', ')}. Latest step seen: ${currentStep}.`,
    `Job stepping: ${state.stalledTicks() >= 1 ? `NO, stalled for ~${state.stalledTicks() * meta.tickSeconds}s` : 'yes'}. Step-time slowdown vs. start: ${((state.slowdown() - 1) * 100).toFixed(0)}%.`,
    `Recent rank-0 training lines: ${state.trainSummary().join(' || ') || 'none'}`,
    `Perf table (plain code, from ${state.lastPerf.size} nodes): ${JSON.stringify(state.perfSummary())}`,
    `Tripwires fired: ${tripwires(lines).join(', ') || 'none'}`,
    `Non-routine log lines (${state.droppedLines} routine lines of ${state.totalLines} were dropped by plain code):`,
    ...rendered,
  ].join('\n');
  return { text, ids, currentStep };
}

/**
 * Plain-code guard. The model proposes; this decides if a human may approve it.
 * Checks: evidence lines are real, node and GPU exist, action is allowed and fits the class,
 * resume step is a real checkpoint, confidence is high enough.
 */
export function guard(d, bundle, meta) {
  const issues = [];
  if (!d || typeof d !== 'object') return { ok: false, needsHuman: true, issues: ['Model reply was not valid JSON'], evidence: [] };
  if (!(d.class in CLASSES) && d.class !== 'other') issues.push(`Unknown class "${d.class}"`);
  if (!(d.action in ACTIONS)) issues.push(`Action "${d.action}" is not on the allowed list`);
  const evidence = [];
  for (const id of (d.evidence || []).slice(0, 3)) {
    const l = bundle.ids.get(String(id).trim());
    if (!l) issues.push(`Evidence ${id} does not exist in the logs`);
    else evidence.push({ id, node: l.node, src: l.src, text: l.text });
  }
  if (!evidence.length) issues.push('No verifiable evidence lines');
  const needsNode = ['cordon_node_resume', 'reset_gpu_resume', 'drain_node_at_checkpoint'].includes(d.action);
  const validNode = typeof d.node === 'string' && /^gpu-node-\d{3}$/.test(d.node) && +d.node.slice(-3) < meta.nodes;
  if (needsNode && !validNode) issues.push(`Action needs a real node, got "${d.node}"`);
  if (d.action === 'reset_gpu_resume' && !(Number.isInteger(d.gpu) && d.gpu >= 0 && d.gpu < meta.gpusPerNode)) issues.push('GPU reset needs a GPU index 0-7');
  if (validNode && needsNode && evidence.length && !evidence.some((e) => e.node === d.node || e.text.includes(d.node) || e.text.includes(nodeIpOf(d.node)))) issues.push(`No evidence line comes from ${d.node}`);
  if (['cordon_node_resume', 'reset_gpu_resume', 'rollback_skip_shard', 'free_checkpoint_storage', 'revert_config'].includes(d.action)) {
    if (!meta.checkpoints.includes(d.resume_step)) issues.push(`Resume step ${d.resume_step} is not a saved checkpoint`);
  }
  if (d.action === 'rollback_skip_shard' && !/^shard-\d{6}$/.test(d.shard || '')) issues.push('Rollback needs the bad shard id');
  // Fixed playbook: each cause has the fixes it may use. Anything else needs a human.
  const PLAYBOOK = {
    gpu_fell_off_bus: ['cordon_node_resume'],
    gpu_ecc_dbe: ['cordon_node_resume'],
    nvlink_fatal: ['cordon_node_resume'],
    ib_link_down: ['cordon_node_resume'],
    gsp_timeout: ['reset_gpu_resume', 'cordon_node_resume'],
    thermal_straggler: ['drain_node_at_checkpoint', 'cordon_node_resume'],
    bad_data_shard: ['rollback_skip_shard'],
    checkpoint_disk_full: ['free_checkpoint_storage'],
    oom_after_config_change: ['revert_config'],
    storage_hang: ['page_storage_oncall'],
    row_remap_pending: ['monitor_only'],
    healthy: ['monitor_only'],
  };
  if (PLAYBOOK[d.class] && !PLAYBOOK[d.class].includes(d.action)) issues.push(`Playbook: "${d.action}" is not an approved fix for ${d.class}`);
  // Never kill a running, healthy job on a low-risk signal.
  if (d.class === 'row_remap_pending' && d.action !== 'monitor_only') issues.push('Xid 63 alone must not stop a running job');
  if (['storage_hang', 'checkpoint_disk_full'].includes(d.class) && needsNode) issues.push('Storage problems must not cordon GPU nodes');
  const conf = Number(d.confidence ?? 0);
  const needsHuman = issues.length > 0 || conf < 0.6;
  return { ok: issues.length === 0, needsHuman, issues, evidence, confidence: conf };
}

function nodeIpOf(name) {
  const i = +name.slice(-3);
  return `10.20.${Math.floor(i / 64) + 1}.${(i % 64) + 10}`;
}

/**
 * Rule book baseline: what a typical alert-rules setup does with no model.
 * Used (a) in the eval as the bar to beat and (b) as Fuse's fallback when the model API is down.
 */
export function rules(state, meta) {
  const lines = state.history;
  const xid = lines.find((l) => /NVRM: Xid \(PCI:[^)]+\): (\d+)/.test(l.text));
  const ckpt = meta.checkpoints[meta.checkpoints.length - 1];
  if (xid) {
    const code = +xid.text.match(/: (\d+), pid/)[1];
    const cls = { 79: 'gpu_fell_off_bus', 48: 'gpu_ecc_dbe', 74: 'nvlink_fatal', 119: 'gsp_timeout', 63: 'row_remap_pending' }[code] || 'other';
    return { class: cls, node: xid.node, gpu: null, action: code === 119 ? 'reset_gpu_resume' : 'cordon_node_resume', resume_step: ckpt, root_cause: `Rule: Xid ${code} seen on ${xid.node} -> drain node`, confidence: 0.5 };
  }
  if (lines.some((l) => /No space left/.test(l.text))) return { class: 'checkpoint_disk_full', node: null, action: 'free_checkpoint_storage', resume_step: ckpt, root_cause: 'Rule: ENOSPC', confidence: 0.5 };
  if (lines.some((l) => /OutOfMemoryError/.test(l.text))) return { class: 'oom_after_config_change', node: null, action: 'monitor_only', resume_step: null, root_cause: 'Rule: OOM -> alert owner', confidence: 0.5 };
  if (lines.some((l) => /non-finite loss/.test(l.text))) return { class: 'bad_data_shard', node: null, action: 'rollback_skip_shard', resume_step: ckpt, shard: null, root_cause: 'Rule: NaN loss -> roll back', confidence: 0.5 };
  const counts = (re) => {
    const c = new Map();
    for (const l of lines) if (re.test(l.text)) c.set(l.node, (c.get(l.node) || 0) + 1);
    return [...c.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] || null;
  };
  if (lines.some((l) => /HW_THERMAL_SLOWDOWN/.test(l.text))) return { class: 'thermal_straggler', node: counts(/HW_THERMAL_SLOWDOWN/), action: 'drain_node_at_checkpoint', root_cause: 'Rule: thermal throttle', confidence: 0.5 };
  if (lines.some((l) => /NCCL WARN|Link down/.test(l.text))) return { class: 'ib_link_down', node: counts(/NCCL WARN|Link down/), action: 'cordon_node_resume', resume_step: ckpt, root_cause: 'Rule: node with most NCCL/IB errors', confidence: 0.5 };
  if (lines.some((l) => /not responding/.test(l.text))) return { class: 'storage_hang', node: null, action: 'page_storage_oncall', root_cause: 'Rule: NFS not responding', confidence: 0.5 };
  if (lines.some((l) => /Watchdog caught/.test(l.text))) return { class: 'other', node: counts(/Watchdog caught/), action: 'cordon_node_resume', resume_step: ckpt, root_cause: 'Rule: NCCL timeout on node with most timeouts', confidence: 0.5 };
  return { class: 'healthy', node: null, action: 'monitor_only', root_cause: 'Rule: no alert', confidence: 0.5 };
}

/** Score a diagnosis against the scenario label. */
export function score(d, label) {
  if (!d) return { class: false, node: false, action: false, all: false };
  // A real harmless Xid 63 in a healthy job: calling it out while keeping the job running is also right.
  const benign = ['healthy', 'row_remap_pending'];
  const cls = d.class === label.class || (label.class === 'healthy' && benign.includes(d.class) && d.action === 'monitor_only');
  const node = label.node && label.class !== 'healthy' ? d.node === label.node : true;
  const action = d.action === label.action;
  const detail = label.class === 'bad_data_shard' ? d.shard === label.shard && d.resume_step === label.step : true;
  return { class: cls, node, action, detail, all: cls && node && action && detail };
}
