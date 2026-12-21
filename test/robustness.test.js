// What happens when the model is slow, down, or talks nonsense. Run: npm test
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRun } from '../lib/engine.js';
import { safeJson } from '../lib/llm.js';

function runUntil(kind, diagnoseFn, until = 'diagnosis', ms = 4000) {
  return new Promise((resolve, reject) => {
    const events = [];
    let run;
    const t = setTimeout(() => { run?.stop(); reject(new Error(`no ${until} in ${ms} ms; got ${events.map((e) => e.type).join(',')}`)); }, ms);
    run = createRun({
      kind,
      tickMs: 20,
      mode: 'live',
      watchFn: null,
      diagnoseFn,
      send: (type, data) => {
        events.push({ type, data });
        if (type === until) { clearTimeout(t); setTimeout(() => resolve({ run, events, data }), 0); }
      },
    });
  });
}

test('model down: Fuse falls back to the rule book, says so, and approval stays blocked when evidence is missing', async () => {
  const { run, data } = await runUntil('gpu_fell_off_bus', async () => { throw new Error('fetch failed'); });
  assert.equal(data.source, 'rules-fallback');
  assert.match(data.error, /fetch failed/);
  assert.equal(data.guard.ok, false);
  assert.ok(run.approve().error, 'approve must be refused');
  run.stop();
});

test('model returns garbage (no JSON): the guard blocks it and nothing can be approved', async () => {
  const { run, data } = await runUntil('ib_link_down', async () => ({ d: safeJson('sorry, I cannot help with that'), ms: 5, model: 'x', tokens: { in: 0, out: 0 } }));
  assert.equal(data.guard.ok, false);
  assert.ok(run.approve().error);
  run.stop();
});

test('model invents a node and an evidence line: blocked', async () => {
  const fake = { class: 'gpu_fell_off_bus', node: 'gpu-node-999', gpu: 1, evidence: ['L9999'], action: 'cordon_node_resume', resume_step: 41000, confidence: 0.99, root_cause: 'made up' };
  const { run, data } = await runUntil('gpu_fell_off_bus', async () => ({ d: fake, ms: 5, model: 'x', tokens: { in: 0, out: 0 } }));
  assert.equal(data.guard.ok, false);
  assert.ok(data.guard.issues.some((i) => /does not exist|real node/.test(i)));
  assert.ok(run.approve().error);
  run.stop();
});

test('slow model (3x the tick): the run keeps streaming and still lands one diagnosis', async () => {
  const { run, events } = await runUntil('ib_link_down', async (b) => {
    await new Promise((r) => setTimeout(r, 60));
    const id = [...b.ids.entries()].find(([, l]) => /Link down/.test(l.text))?.[0];
    return { d: { class: 'ib_link_down', node: b.ids.get(id).node, gpu: null, evidence: [id], action: 'cordon_node_resume', resume_step: 41000, confidence: 0.9, root_cause: 'cable' }, ms: 60, model: 'x', tokens: { in: 1, out: 1 } };
  });
  assert.ok(events.filter((e) => e.type === 'tick').length >= 2);
  assert.equal(events.filter((e) => e.type === 'diagnosis').length, 1);
  assert.deepEqual(run.approve(), { ok: true });
});

test('a "no action" verdict never ends the watch: the real failure is still caught later', async () => {
  let calls = 0;
  const { run, events } = await runUntil('gpu_fell_off_bus', async (b) => {
    calls++;
    const xid = [...b.ids.entries()].filter(([, l]) => /NVRM: Xid/.test(l.text));
    const x79 = xid.find(([, l]) => /: 79,/.test(l.text));
    if (!x79) {
      const [id, l] = xid[0];
      return { d: { class: 'row_remap_pending', node: l.node, gpu: null, evidence: [id], action: 'monitor_only', confidence: 0.9, root_cause: 'harmless' }, ms: 1, model: 'x', tokens: { in: 1, out: 1 } };
    }
    return { d: { class: 'gpu_fell_off_bus', node: x79[1].node, gpu: 1, evidence: [x79[0]], action: 'cordon_node_resume', resume_step: 41000, confidence: 0.95, root_cause: 'dead gpu' }, ms: 1, model: 'x', tokens: { in: 1, out: 1 } };
  });
  assert.ok(events.some((e) => e.type === 'note'), 'harmless warning noted first');
  assert.ok(calls >= 2);
  assert.deepEqual(run.approve(), { ok: true });
});
