const $ = (id) => document.getElementById(id);
const fmt$ = (v) => '$' + v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

let S = null; // current run
const nodesEl = $('nodes');
for (let i = 0; i < 128; i++) {
  const d = document.createElement('div');
  d.className = 'node ok';
  d.dataset.n = `gpu-node-${String(i).padStart(3, '0')}`;
  d.title = d.dataset.n;
  nodesEl.appendChild(d);
}

const es = new EventSource('/events');
es.addEventListener('hello', (e) => {
  const h = JSON.parse(e.data);
  const chip = $('live');
  chip.textContent = h.live ? `LIVE · Fireworks · model "${h.models.diagnose}"` : 'NO KEY · rule book only';
  chip.className = 'chip ' + (h.live ? 'live' : 'off');
  const nav = $('scenarios');
  nav.innerHTML = '<span class="lbl">Replay a failure:</span>';
  for (const s of h.scenarios) {
    const b = document.createElement('button');
    b.textContent = s.label;
    b.dataset.kind = s.kind;
    b.onclick = () => start(s.kind);
    nav.appendChild(b);
  }
});

async function start(kind) {
  document.querySelectorAll('.scenarios button').forEach((b) => b.classList.toggle('on', b.dataset.kind === kind));
  await fetch(`/api/start?kind=${kind}`, { method: 'POST' });
}

es.addEventListener('reset', (e) => {
  const r = JSON.parse(e.data);
  S = { ...r, burned: 0, lines: 0, kept: 0, tripAt: null, diagAt: null, evidence: new Set(), stopped: false, lastBurnRate: 0 };
  $('rate').textContent = fmt$(r.costPerMin);
  $('burn').textContent = '$0.00';
  $('burn').className = 'big num';
  $('burnsub').textContent = 'Job healthy';
  $('ttd').textContent = '--';
  $('ttd').className = 'big num';
  $('ttdsub').textContent = 'waiting for trouble';
  $('log').innerHTML = '';
  $('vbody').className = 'vbody idle';
  $('vbody').innerHTML = `<p class="muted">Replaying <b>${esc(r.job)}</b> at 10x speed. Watching ${r.ranks.toLocaleString()} GPUs…</p>`;
  $('race-out').innerHTML = '';
  paintNodes({ silent: [], slow: [], flagged: null });
  logSys(`replay started: ${r.job}, ${r.ranks} ranks, checkpoints ${r.checkpoints.join(', ')}`);
});

es.addEventListener('tick', (e) => {
  const t = JSON.parse(e.data);
  if (!S) return;
  $('tick').textContent = `tick ${t.tick} · ${new Date(t.clusterTime).toISOString().slice(11, 19)} UTC`;
  S.lines += t.total;
  S.kept += t.kept;
  $('lines').textContent = S.lines.toLocaleString();
  $('linesub').textContent = `${S.kept.toLocaleString()} kept for the model (${((1 - S.kept / S.lines) * 100).toFixed(1)}% routine, dropped by plain code)`;
  for (const l of t.sample) logLine(l);
  if (t.burning && !S.stopped) {
    if (S.tripAt === null) S.tripAt = performance.now();
    S.lastBurnRate = t.burnRate;
    animateBurn(S.burned, S.burned + t.burnRate * S.costPerMin * (S.tickSeconds / 60));
    S.burned += t.burnRate * S.costPerMin * (S.tickSeconds / 60);
    $('burn').className = 'big num burning';
    $('burnsub').textContent = t.stalled ? `Job stalled: all ${S.ranks.toLocaleString()} GPUs idle` : `Job ${Math.round((t.slowdown - 1) * 100)}% slower: paying for idle GPUs`;
    if (!S.diagAt) tickStopwatch();
  }
  paintNodes(t.nodes);
});

es.addEventListener('watch', (e) => {
  const w = JSON.parse(e.data);
  if (w.error) return logSys(`watcher error: ${w.error}`);
  logSys(`watcher (${w.model.split('/').pop()}, ${w.ms} ms): ${w.abnormal ? 'ABNORMAL, ' + w.why : 'normal'}`);
});

es.addEventListener('note', (e) => {
  const x = JSON.parse(e.data);
  const d = x.d || {};
  S.notes = (S.notes || '') + `<div class="note"><b>Noted, job unaffected:</b> ${esc(d.root_cause)} <span class="meta">(${x.ms} ms · ${esc((x.model || '').split('/').pop())})</span></div>`;
  $('vbody').innerHTML = S.notes + `<p class="muted">Still watching ${S.ranks.toLocaleString()} GPUs…</p>`;
  logSys(`noted (no action): ${d.class} ${d.node || ''}`);
  loadLedger();
});

es.addEventListener('diagnosing', (e) => {
  const d = JSON.parse(e.data);
  $('vbody').className = 'vbody';
  $('vbody').innerHTML = (S?.notes || '') + `<p class="pulse">Reading the evidence…</p><p class="meta">woke on: ${esc(d.why)}</p>`;
  logSys(`diagnoser woken: ${d.why}`);
});

es.addEventListener('diagnosis', (e) => {
  const x = JSON.parse(e.data);
  if (!S) return;
  S.diagAt = performance.now();
  const secs = S.tripAt ? (S.diagAt - S.tripAt) / 1000 : x.ms / 1000;
  $('ttd').textContent = `${secs.toFixed(1)} s`;
  $('ttd').className = 'big num done';
  $('ttdsub').textContent = `model call ${x.ms} ms · ${x.source === 'model' ? (x.model || '').split('/').pop() : x.source}`;
  const d = x.d || {};
  const g = x.guard;
  for (const ev of g.evidence || []) S.evidence.add(ev.text);
  markEvidence();
  const checks = [
    ['Evidence lines exist in the real logs', !(g.issues || []).some((i) => /Evidence|evidence/.test(i))],
    ['Action is on the allowed list and fits the cause', !(g.issues || []).some((i) => /Action|allowed|must not/.test(i))],
    ['Node and GPU are real', !(g.issues || []).some((i) => /node|GPU index/.test(i))],
    ['Resume point is a saved checkpoint', !(g.issues || []).some((i) => /checkpoint|Rollback/.test(i))],
    [`Confidence ${(g.confidence ?? 0).toFixed(2)} (needs 0.60)`, (g.confidence ?? 0) >= 0.6],
  ];
  const fallback = x.source !== 'model' ? `<div class="warn-box">Model unavailable (${esc(x.error || x.source)}). This is the rule book's guess: low confidence, a human must check it.</div>` : '';
  const hourCost = S.costPerMin * 60 * (S.lastBurnRate || 1);
  $('vbody').innerHTML = (S.notes || '') + `
    <div class="cls">${esc(x.classLabel)}</div>
    <div class="where">${esc(d.node || 'not a single node')}${Number.isInteger(d.gpu) ? ' · GPU ' + d.gpu : ''}</div>
    <p class="rc">${esc(d.root_cause)}</p>
    ${d.why_not_symptoms ? `<p class="sym">${esc(d.why_not_symptoms)}</p>` : ''}
    ${fallback}
    <h3>Evidence (from the real log stream)</h3>
    ${(g.evidence || []).map((ev) => `<div class="ev-line">${esc(ev.node)} · ${esc(ev.text)}</div>`).join('') || '<p class="muted">none verified</p>'}
    <h3>Proposed fix</h3>
    <div class="action">${esc(x.actionText)}${d.resume_step ? ` <span class="meta">→ resume from step ${d.resume_step}</span>` : ''}${d.shard ? ` <span class="meta">skip ${esc(d.shard)}</span>` : ''}${d.config_key ? ` <span class="meta">revert ${esc(d.config_key)}</span>` : ''}</div>
    <h3>Safety checks (plain code)</h3>
    <ul class="checks">${checks.map(([t, ok]) => `<li class="${ok ? 'y' : 'n'}">${esc(t)}</li>`).join('')}</ul>
    ${(g.issues || []).length ? `<div class="warn-box">${g.issues.map(esc).join('<br>')}</div>` : ''}
    <div class="row">
      <button class="approve" id="approve" ${g.ok ? '' : 'disabled'}>${g.ok ? 'Approve fix' : 'Blocked: needs human review'}</button>
      <span class="meta">If a person took 1 hour to find this: ${fmt$(hourCost)}</span>
    </div>
    <details class="truth"><summary>Answer key (simulated scenario)</summary>${esc(JSON.stringify(x.truth))}</details>`;
  const btn = $('approve');
  if (btn) btn.onclick = approve;
  logSys(`diagnosis in ${x.ms} ms → ${d.class} ${d.node || ''} → ${d.action}`);
  loadLedger();
});

es.addEventListener('approved', (e) => {
  const a = JSON.parse(e.data);
  S.stopped = true;
  $('burn').className = 'big num stopped';
  $('burnsub').textContent = 'Stopped. Fix approved by a human.';
  const box = document.createElement('div');
  box.className = 'done-box';
  box.innerHTML = a.action === 'monitor_only' || a.action === 'drain_node_at_checkpoint'
    ? `Approved. The job keeps running${a.node ? `; ${esc(a.node)} is swapped out at the next checkpoint` : ''}.`
    : `Approved. ${a.node ? esc(a.node) + ' cordoned, hot spare joined. ' : ''}${a.resume_step ? 'Job resuming from step ' + a.resume_step + '.' : 'Job resuming.'}`;
  $('vbody').appendChild(box);
  logSys(`human approved: ${a.action}`);
});

async function approve() {
  const r = await fetch('/api/approve', { method: 'POST' });
  if (!r.ok) alert((await r.json()).error);
  $('approve').disabled = true;
}

$('race').onclick = async () => {
  const out = $('race-out');
  out.innerHTML = '<div class="lane"><span class="pulse">Racing the same diagnosis on two models…</span></div>';
  const r = await (await fetch('/api/race', { method: 'POST' })).json();
  if (r.error) { out.innerHTML = `<div class="lane">${esc(r.error)}</div>`; return; }
  const lanes = [r.fast, r.std];
  const best = Math.min(...lanes.filter((l) => !l.error).map((l) => l.ms));
  out.innerHTML = lanes.map((l) => `<div class="lane ${l.ms === best && !l.error ? 'win' : ''}">
      <div class="meta">${esc(l.lane)} · ${esc((l.model || '').split('/').pop())}</div>
      <div class="t">${l.error ? 'error' : (l.ms / 1000).toFixed(2) + ' s'}</div>
      <div class="meta">${l.error ? esc(l.error) : `${esc(l.class)} ${esc(l.node || '')} · cluster burn during this call: ${fmt$((l.ms / 60000) * r.costPerMin)}`}</div></div>`).join('');
  loadLedger();
};

async function loadLedger() {
  const rows = await (await fetch('/api/ledger')).json();
  $('ledger').innerHTML = rows.slice().reverse().map((r) => `<tr><td>${esc(r.role)}</td><td>${esc((r.model || r.asked || '').split('/').pop())}${r.asked === 'auto' ? ' <span class="muted">(auto)</span>' : ''}</td><td class="r">${r.ms}</td><td class="r">${r.ok ? (r.in + r.out).toLocaleString() : esc(r.error)}</td></tr>`).join('');
}

function paintNodes(n) {
  const silent = new Set(n.silent || []);
  const slow = new Set(n.slow || []);
  const allSilent = silent.has('ALL NODES (job not stepping)');
  for (const el of nodesEl.children) {
    const name = el.dataset.n;
    el.className = 'node ' + (allSilent ? 'idle' : silent.has(name) ? 'silent' : slow.has(name) ? 'slow' : 'ok');
    if (S?.flagged === name) el.classList.add('flag');
  }
}

es.addEventListener('diagnosis', (e) => {
  const x = JSON.parse(e.data);
  if (S) S.flagged = x.d?.node || null;
  for (const el of nodesEl.children) el.classList.toggle('flag', el.dataset.n === S.flagged);
  S.allIdle = true;
});

function logLine(l) {
  const log = $('log');
  const div = document.createElement('div');
  div.className = l.routine ? 'routine' : 'hot' + (l.src === 'kernel' ? ' k' : '');
  div.textContent = `${l.node.padEnd(13)} ${l.text}`;
  div.dataset.text = l.text;
  log.appendChild(div);
  while (log.children.length > 600) log.removeChild(log.firstChild);
  log.scrollTop = log.scrollHeight;
}
function logSys(t) {
  const div = document.createElement('div');
  div.className = 'sys';
  div.textContent = `── fuse ── ${t}`;
  $('log').appendChild(div);
  $('log').scrollTop = $('log').scrollHeight;
}
function markEvidence() {
  for (const el of $('log').children) if (S.evidence.has(el.dataset.text)) el.classList.add('ev');
}

let burnAnim = null;
function animateBurn(from, to) {
  cancelAnimationFrame(burnAnim);
  const t0 = performance.now();
  const dur = 950;
  const f = (now) => {
    if (S?.stopped) return;
    const p = Math.min(1, (now - t0) / dur);
    $('burn').textContent = fmt$(from + (to - from) * p);
    if (p < 1) burnAnim = requestAnimationFrame(f);
  };
  burnAnim = requestAnimationFrame(f);
}
let sw = null;
function tickStopwatch() {
  if (sw) return;
  const f = () => {
    if (!S || S.diagAt || S.tripAt === null) { sw = null; return; }
    $('ttd').textContent = ((performance.now() - S.tripAt) / 1000).toFixed(1) + ' s';
    $('ttdsub').textContent = 'reading…';
    sw = requestAnimationFrame(f);
  };
  sw = requestAnimationFrame(f);
}
