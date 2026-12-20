// Written by Claude Code running through Fireworks Nexus (model "auto"), reviewed by us. Run: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildScenario } from '../lib/sim.js';
import { ClusterState } from '../lib/signals.js';
import { buildBundle, guard, rules, score } from '../lib/fuse.js';

function build(kind) {
  const sc = buildScenario({ kind, seed: 1 });
  const st = new ClusterState(sc.meta);
  for (let i = 0; i <= sc.failTick + 2; i++) st.ingest(i, sc.ticks[i]);
  const b = buildBundle(st, sc.meta);
  const label = sc.label ?? sc.truth ?? sc.meta.label ?? sc.meta.truth;
  return { sc, st, meta: sc.meta, b, label };
}

function evidenceFrom(b, match) {
  for (const [id, l] of b.ids) {
    if (match(l)) return { id, node: l.node, line: l };
  }
  return null;
}

function evidenceIdFor(b, node) {
  for (const [id, l] of b.ids) {
    if (l.node === node) return id;
  }
  const first = b.ids.keys().next();
  assert.ok(!first.done, 'expected at least one log line');
  return first.value;
}

function correctDiagnosis({ b, meta, label }) {
  const ev = evidenceFrom(b, (l) => l.node === label.node);
  assert.ok(ev, `expected an evidence line from ${label.node}`);
  const resume = meta.checkpoints.includes(label.step)
    ? label.step
    : meta.checkpoints[meta.checkpoints.length - 1];
  return {
    class: label.class,
    node: label.node,
    gpu: Number.isInteger(label.gpu) ? label.gpu : null,
    root_cause: 'The labelled root cause',
    why_not_symptoms: 'The loud lines are symptoms',
    evidence: [ev.id],
    action: label.action,
    resume_step: resume,
    shard: label.shard ?? null,
    config_key: label.config_key ?? null,
    confidence: 0.9,
  };
}

test('guard rejects a non-JSON reply (null)', () => {
  const { b, meta } = build('ib_link_down');
  const r = guard(null, b, meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.deepEqual(r.issues, ['Model reply was not valid JSON']);
  assert.deepEqual(r.evidence, []);
});

test('guard rejects evidence ids that do not exist in the bundle', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  d.evidence = ['L99999'];
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.some((i) => /does not exist in the logs/.test(i)), r.issues.join('; '));
  assert.deepEqual(r.evidence, []);
});

test('guard rejects actions that are not on the allowed list', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  d.action = 'not_a_real_action';
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.some((i) => /not on the allowed list/.test(i)), r.issues.join('; '));
});

test('guard rejects cordon_node_resume without a real node', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  d.action = 'cordon_node_resume';
  d.node = `gpu-node-${String(ctx.meta.nodes).padStart(3, '0')}`;
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.some((i) => /needs a real node/.test(i)), r.issues.join('; '));
});

test('guard rejects a resume_step that is not a saved checkpoint', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  d.action = 'cordon_node_resume';
  d.resume_step = Math.max(...ctx.meta.checkpoints) + 1;
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.some((i) => /is not a saved checkpoint/.test(i)), r.issues.join('; '));
});

test('guard blocks cordoning a GPU node for storage_hang', () => {
  const ctx = build('storage_hang');
  const node = 'gpu-node-000';
  const d = {
    class: 'storage_hang',
    node,
    gpu: null,
    root_cause: 'NFS is not responding',
    why_not_symptoms: 'NCCL timeouts are symptoms of blocked storage',
    evidence: [evidenceIdFor(ctx.b, node)],
    action: 'cordon_node_resume',
    resume_step: ctx.meta.checkpoints[ctx.meta.checkpoints.length - 1],
    shard: null,
    config_key: null,
    confidence: 0.9,
  };
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.includes('Storage problems must not cordon GPU nodes'), r.issues.join('; '));
});

test('guard blocks stopping the job for row_remap_pending', () => {
  const ctx = build('row_remap_pending');
  const node = 'gpu-node-000';
  const d = {
    class: 'row_remap_pending',
    node,
    gpu: null,
    root_cause: 'Xid 63 row remap pending on one GPU',
    why_not_symptoms: 'No other ranks are failing',
    evidence: [evidenceIdFor(ctx.b, node)],
    action: 'cordon_node_resume',
    resume_step: ctx.meta.checkpoints[ctx.meta.checkpoints.length - 1],
    shard: null,
    config_key: null,
    confidence: 0.9,
  };
  const r = guard(d, ctx.b, ctx.meta);
  assert.equal(r.ok, false);
  assert.equal(r.needsHuman, true);
  assert.ok(r.issues.includes('Xid 63 alone must not stop a running job'), r.issues.join('; '));
});

test('guard flags confidence below 0.6 as needing a human', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  d.confidence = 0.59;
  const low = guard(d, ctx.b, ctx.meta);
  assert.deepEqual(low.issues, []);
  assert.equal(low.ok, true);
  assert.equal(low.needsHuman, true);
  assert.equal(low.confidence, 0.59);

  const boundary = guard({ ...d, confidence: 0.6 }, ctx.b, ctx.meta);
  assert.deepEqual(boundary.issues, []);
  assert.equal(boundary.ok, true);
  assert.equal(boundary.needsHuman, false);
});

test('guard accepts a correct diagnosis built from the scenario label', () => {
  const ctx = build('ib_link_down');
  const d = correctDiagnosis(ctx);
  assert.equal(ctx.label.class, 'ib_link_down');
  const r = guard(d, ctx.b, ctx.meta);
  assert.deepEqual(r.issues, []);
  assert.equal(r.ok, true);
  assert.equal(r.needsHuman, false);
  assert.equal(r.evidence.length, 1);
  assert.equal(r.evidence[0].node, ctx.label.node);
  assert.equal(score(d, ctx.label).all, true);
});

test('score() requires class, node, action and shard/step detail to match', () => {
  const label = { class: 'ib_link_down', node: 'gpu-node-007', action: 'cordon_node_resume' };
  assert.deepEqual(
    score({ class: 'ib_link_down', node: 'gpu-node-007', action: 'cordon_node_resume' }, label),
    { class: true, node: true, action: true, detail: true, all: true },
  );

  const wrongNode = score({ class: 'ib_link_down', node: 'gpu-node-008', action: 'cordon_node_resume' }, label);
  assert.equal(wrongNode.class, true);
  assert.equal(wrongNode.node, false);
  assert.equal(wrongNode.all, false);

  const shardLabel = {
    class: 'bad_data_shard',
    node: null,
    action: 'rollback_skip_shard',
    shard: 'shard-000042',
    step: 1200,
  };
  const shardDx = {
    class: 'bad_data_shard',
    node: null,
    action: 'rollback_skip_shard',
    shard: 'shard-000042',
    resume_step: 1200,
  };
  assert.equal(score(shardDx, shardLabel).all, true);

  const wrongShard = score({ ...shardDx, shard: 'shard-000043' }, shardLabel);
  assert.equal(wrongShard.detail, false);
  assert.equal(wrongShard.all, false);

  const wrongStep = score({ ...shardDx, resume_step: 1100 }, shardLabel);
  assert.equal(wrongStep.detail, false);
  assert.equal(wrongStep.all, false);

  assert.deepEqual(score(null, label), { class: false, node: false, action: false, all: false });
});

test('score() accepts a benign row_remap_pending call that keeps a healthy job running', () => {
  const label = { class: 'healthy', node: null, action: 'monitor_only' };

  const benign = score(
    { class: 'row_remap_pending', node: 'gpu-node-001', action: 'monitor_only' },
    label,
  );
  assert.equal(benign.class, true);
  assert.equal(benign.node, true);
  assert.equal(benign.action, true);
  assert.equal(benign.all, true);

  assert.equal(score({ class: 'healthy', node: null, action: 'monitor_only' }, label).all, true);

  const stops = score(
    { class: 'row_remap_pending', node: 'gpu-node-001', action: 'cordon_node_resume' },
    label,
  );
  assert.equal(stops.class, false);
  assert.equal(stops.all, false);
});

test('rules() is wrong on the ib_link_down seed-1 case', () => {
  const { st, meta, label } = build('ib_link_down');
  const r = rules(st, meta);
  const s = score(r, label);
  assert.equal(s.all, false, `rules() should not fully match the label: ${JSON.stringify(r)}`);
});
