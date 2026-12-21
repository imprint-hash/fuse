const $ = (id) => document.getElementById(id);
const fmt$ = (v) => '$' + v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const short = (m) => String(m || '').split('/').pop();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- transport: local server (SSE) or website (engine in the browser) ----------
const params = new URLSearchParams(location.search);
const LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname) && !params.has('web');
let es;
let api;
if (LOCAL) {
  es = new EventSource('/events');
  api = async (path) => (await fetch(path, { method: path.includes('ledger') ? 'GET' : 'POST' })).json();
} else {
  ({ es, api } = await makeWeb());
}

// Website: the same engine runs in the browser. Live mode sends Fuse's prompts to a Vercel
// function that holds the Fireworks key (capped). If live is off or the budget is used up,
// Fuse replays the answers Nexus Auto gave in a recorded live run, and says so.
async function makeWeb() {
  const [{ createRun, demoList }, rec, health] = await Promise.all([
    import('./lib/engine.js'),
    fetch('./recorded.json').then((r) => r.json()),
    fetch('/api/llm').then((r) => (r.ok ? r.json() : { live: false })).catch(() => ({ live: false })),
  ]);
  let live = !!health.live && !params.has('replay');
  const listeners = {};
  let hello = null;
  const fake = {
    addEventListener(t, f) {
      (listeners[t] ||= []).push(f);
      if (t === 'hello' && hello) setTimeout(() => f({ data: JSON.stringify(hello) }), 0);
    },
  };
  const emit = (t, d) => (listeners[t] || []).forEach((f) => f({ data: JSON.stringify(d) }));
  const ledger = [];
  let run = null;
  const post = async (role, text) => {
    const r = await fetch('/api/llm', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ role, text }) });
    const j = await r.json();
    if (r.status === 429) {
      live = false;
      emit('mode', { live: false, reason: j.error });
    }
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  };
  hello = { mode: live ? 'web-live' : 'replay', recordedAt: rec.recordedAt, models: rec.models, scenarios: demoList() };
  const call = async (path) => {
    const u = new URL(path, location.href);
    const p = u.pathname;
    if (p.endsWith('/api/start')) {
      run?.stop();
      const kind = u.searchParams.get('kind');
      const r = rec.scenarios[kind];
      let i = 0;
      run = createRun({
        kind, tickMs: 1000, mode: live ? 'live' : 'replay', models: rec.models, send: emit,
        watchFn: async (fresh, tick) => {
          if (live) {
            try {
              const w = await post('watch', fresh.slice(-60).map((l) => `${l.node} ${l.src}: ${l.text}`).join('\n'));
              ledger.push({ role: 'watch', asked: 'auto', model: w.model, ms: w.ms, ok: true, in: w.tokens, out: 0 });
              return w;
            } catch { return null; }
          }
          const w = r.watches[tick];
          if (!w) return null;
          await sleep(w.ms);
          ledger.push({ role: 'watch (rec)', asked: 'auto', model: w.model, ms: w.ms, ok: true, in: w.tokens, out: 0 });
          return w;
        },
        diagnoseFn: async (bundle) => {
          const recorded = r.diagnoses[i++];
          if (live) {
            try {
              const x = await post('diagnose', bundle.text);
              ledger.push({ role: 'diagnose', asked: 'auto', model: x.model, ms: x.ms, ok: true, in: x.tokens.in, out: x.tokens.out });
              return { ...x, source: 'model' };
            } catch { /* fall through to the recording */ }
          }
          if (!recorded) throw new Error('no recorded answer for this step');
          await sleep(recorded.ms);
          ledger.push({ role: 'diagnose (rec)', asked: 'auto', model: recorded.model, ms: recorded.ms, ok: true, in: recorded.tokens.in, out: recorded.tokens.out });
          return { ...recorded, source: 'recorded' };
        },
      });
      run.rec = r;
      return { ok: true };
    }
    if (p.endsWith('/api/approve')) return run ? run.approve() : { error: 'nothing to approve' };
    if (p.endsWith('/api/race')) {
      if (!run) return { error: 'Run a failure first' };
      if (live) {
        try {
          const text = run.bundle().text;
          const [fast, std] = await Promise.all([post('raceFast', text), post('raceStd', text)]);
          const lane = (x, name) => ({ lane: name, model: x.model, ms: x.ms, class: x.d?.class, node: x.d?.node, tokens: x.tokens });
          const out = { fast: lane(fast, 'Ultra-fast'), std: lane(std, 'Standard') };
          for (const l of [out.fast, out.std]) ledger.push({ role: 'race', asked: l.lane, model: l.model, ms: l.ms, ok: true, in: l.tokens.in, out: l.tokens.out });
          return { ...out, costPerMin: (1024 * 2.5) / 60 };
        } catch { /* fall back to recording */ }
      }
      if (!run.rec?.race?.fast) return { error: 'No recorded race for this failure' };
      const { fast, std } = run.rec.race;
      await sleep(Math.max(fast.ms, std.ms));
      for (const l of [fast, std]) ledger.push({ role: 'race (rec)', asked: l.lane, model: l.model, ms: l.ms, ok: true, in: l.tokens.in, out: l.tokens.out });
      return { fast, std, costPerMin: (1024 * 2.5) / 60, recorded: true };
    }
    if (p.endsWith('/api/ledger')) return ledger.slice(-80);
    return { error: 'unknown' };
  };
  return { es: fake, api: call };
}

// ---------- page ----------
let S = null;
const heat = $('heat');
for (let n = 0; n < 128; n++) {
  for (let g = 0; g < 8; g++) {
    const c = document.createElement('i');
    c.dataset.n = `gpu-node-${String(n).padStart(3, '0')}`;
    c.dataset.g = g;
    c.title = `${c.dataset.n} · GPU ${g}`;
    heat.appendChild(c);
  }
}
const pipe = (s, state) => {
  const el = document.querySelector(`.st[data-s="${s}"]`);
  el.classList.remove('active', 'done', 'fail', 'busy');
  if (state) state.split(' ').forEach((c) => el.classList.add(c));
};
const resetPipe = () => ['logs', 'filter', 'watch', 'diagnose', 'guard', 'human'].forEach((s) => pipe(s, ''));

function setMode(h) {
  const m = $('mode');
  if (h.mode === 'replay') {
    m.textContent = `REPLAY · recorded live run ${String(h.recordedAt || '').slice(0, 10)}`;
    m.className = 'pill replay';
    $('modenote').textContent = 'Website replay: the answers are the exact ones Fireworks Nexus Auto gave in a recorded live run.';
  } else if (h.mode === 'web-live') {
    m.textContent = 'LIVE · Fireworks Nexus Auto';
    m.className = 'pill live';
    $('modenote').textContent = 'Live: every diagnosis below is a real call to Fireworks right now.';
  } else {
    m.textContent = h.live ? 'LIVE · Fireworks Nexus Auto' : 'NO KEY · rule book only';
    m.className = 'pill ' + (h.live ? 'live' : '');
  }
}

es.addEventListener('hello', (e) => {
  const h = JSON.parse(e.data);
  setMode(h);
  const sel = $('kind');
  sel.innerHTML = h.scenarios.map((s) => `<option value="${s.kind}">${esc(s.label)}</option>`).join('');
});
es.addEventListener('mode', (e) => {
  const m = JSON.parse(e.data);
  if (!m.live) setMode({ mode: 'replay', recordedAt: '' });
});

$('run').onclick = () => api(`/api/start?kind=${$('kind').value}`);

es.addEventListener('reset', (e) => {
  const r = JSON.parse(e.data);
  S = { ...r, burned: 0, lines: 0, kept: 0, calls: 0, tripAt: null, diagAt: null, evidence: new Set(), stopped: false, lastBurnRate: 0, flagged: null, flaggedGpu: null, notes: '' };
  $('rate').textContent = fmt$(r.costPerMin);
  $('burn').textContent = '$0.00';
  $('burn').className = 'v mono';
  chip('burnchip', 'job healthy', '');
  $('ttd').textContent = '--';
  $('ttd').className = 'v mono';
  chip('ttdchip', 'waiting for trouble', '');
  $('calls').textContent = '0';
  $('log').innerHTML = '';
  $('notes').innerHTML = '';
  $('sev').textContent = 'watching';
  $('sev').className = 'sev ok';
  $('vbody').innerHTML = `<p class="muted">Watching ${r.ranks.toLocaleString()} GPUs. Replaying <span class="mono">${esc(r.job)}</span> at 10x…</p>`;
  $('race-out').innerHTML = '';
  resetPipe();
  logSys(`replay started: ${r.ranks} ranks, checkpoints ${r.checkpoints.join(', ')}`);
});

es.addEventListener('tick', (e) => {
  const t = JSON.parse(e.data);
  if (!S) return;
  $('tick').textContent = `tick ${t.tick} · ${new Date(t.clusterTime).toISOString().slice(11, 19)} UTC`;
  S.lines += t.total;
  S.kept += t.kept;
  $('lines').textContent = S.lines.toLocaleString();
  chip('linechip', `${((1 - S.kept / S.lines) * 100).toFixed(1)}% routine, dropped by code`, '');
  pipe('logs', 'done');
  pipe('filter', 'done');
  for (const l of t.sample) logLine(l);
  if (t.burning && !S.stopped) {
    if (S.tripAt === null) S.tripAt = performance.now();
    S.lastBurnRate = t.burnRate;
    const add = t.burnRate * S.costPerMin * (S.tickSeconds / 60);
    animateBurn(S.burned, S.burned + add);
    S.burned += add;
    $('burn').className = 'v mono burning';
    chip('burnchip', t.stalled ? 'job stalled' : `${Math.round((t.slowdown - 1) * 100)}% slower`, 'bad');
    if (!S.diagAt) tickStopwatch();
  }
  if (t.stalled) { $('gpus').innerHTML = '0<small>/1,024</small>'; chip('gpuchip', 'all waiting on one fault', 'bad'); }
  else if (t.slowdown > 1.08) { $('gpus').innerHTML = '1,024<small>/1,024</small>'; chip('gpuchip', `${Math.round((t.slowdown - 1) * 100)}% slower`, 'warn'); }
  else if (!S.stopped) { $('gpus').innerHTML = '1,024<small>/1,024</small>'; chip('gpuchip', 'all stepping', 'ok'); }
  paintHeat(t.nodes, t.stalled);
});

es.addEventListener('watch', (e) => {
  const w = JSON.parse(e.data);
  if (w.error) return logSys(`watcher error: ${w.error}`);
  countCall();
  pipe('watch', w.abnormal ? 'active' : 'done');
  logSys(`watcher (${short(w.model)}, ${w.ms} ms): ${w.abnormal ? 'ABNORMAL, ' + w.why : 'normal'}`);
});

es.addEventListener('diagnosing', (e) => {
  const d = JSON.parse(e.data);
  pipe('diagnose', 'active busy');
  pipe('guard', '');
  $('sev').textContent = 'investigating';
  $('sev').className = 'sev warn';
  $('vbody').innerHTML = `<p class="pulse">Reading the evidence…</p><p class="meta">woke on: ${esc(d.why)}</p>`;
  logSys(`diagnoser woken: ${d.why}`);
});

es.addEventListener('note', (e) => {
  const x = JSON.parse(e.data);
  const d = x.d || {};
  countCall();
  pipe('diagnose', 'done');
  pipe('guard', 'done');
  $('notes').insertAdjacentHTML('beforeend', `<div class="note"><div><b>Noted, job unaffected.</b> ${esc(d.root_cause)} <span class="meta">${x.ms} ms · ${esc(short(x.model))}${x.source === 'recorded' ? ' · recorded' : ''}</span></div></div>`);
  $('sev').textContent = 'watching';
  $('sev').className = 'sev ok';
  $('vbody').innerHTML = `<p class="muted">Still watching ${S.ranks.toLocaleString()} GPUs…</p>`;
  logSys(`noted, no action: ${d.class} ${d.node || ''}`);
  loadLedger();
});

es.addEventListener('diagnosis', (e) => {
  const x = JSON.parse(e.data);
  if (!S) return;
  countCall();
  S.diagAt = performance.now();
  const secs = S.tripAt ? (S.diagAt - S.tripAt) / 1000 : x.ms / 1000;
  $('ttd').textContent = `${secs.toFixed(1)} s`;
  $('ttd').className = 'v mono done';
  const live = ['model', 'recorded'].includes(x.source);
  chip('ttdchip', live ? `model ${x.ms} ms · ${short(x.model)}${x.source === 'recorded' ? ' (rec)' : ''}` : x.source, live ? 'lime' : 'warn');
  const d = x.d || {};
  const g = x.guard;
  S.flagged = d.node || null;
  S.flaggedGpu = Number.isInteger(d.gpu) ? d.gpu : null;
  for (const ev of g.evidence || []) S.evidence.add(ev.text);
  markEvidence();
  pipe('diagnose', 'done');
  pipe('guard', g.ok ? 'done' : 'fail');
  pipe('human', g.ok ? 'active busy' : '');
  $('sev').textContent = d.action === 'monitor_only' ? 'minor' : 'critical';
  $('sev').className = 'sev ' + (d.action === 'monitor_only' ? 'warn' : 'crit');
  const issues = g.issues || [];
  const checks = [
    ['Evidence lines exist in the real log stream', !issues.some((i) => /vidence/.test(i))],
    ['Fix is in the approved playbook for this cause', !issues.some((i) => /Action|allowed|must not|Playbook/.test(i))],
    ['Node and GPU are real', !issues.some((i) => /node|GPU index/.test(i))],
    ['Resume point is a saved checkpoint', !issues.some((i) => /checkpoint|Rollback/.test(i))],
    [`Confidence ${(g.confidence ?? 0).toFixed(2)} (needs 0.60)`, (g.confidence ?? 0) >= 0.6],
  ];
  const fallback = !live ? `<div class="warn-box">Model unavailable (${esc(x.error || x.source)}). This is the rule book's guess: a human must check it.</div>` : '';
  const hourCost = S.costPerMin * 60 * (S.lastBurnRate || 1);
  $('vbody').innerHTML = `
    <div class="cls">${esc(x.classLabel)}</div>
    <div class="where">${esc(d.node || 'not a single node')}${Number.isInteger(d.gpu) ? ' · GPU ' + d.gpu : ''}</div>
    <p class="rc">${esc(d.root_cause)}</p>
    ${d.why_not_symptoms ? `<p class="sym">${esc(d.why_not_symptoms)}</p>` : ''}
    ${fallback}
    <h3>Evidence from the log stream</h3>
    ${(g.evidence || []).map((ev) => `<div class="ev-line">${esc(ev.node)} · ${esc(ev.text)}</div>`).join('') || '<p class="muted">none verified</p>'}
    <h3>Proposed fix</h3>
    <div class="action">${esc(x.actionText)}${d.resume_step ? ` <span class="meta">→ resume from step ${d.resume_step}</span>` : ''}${d.shard ? ` <span class="meta">· skip ${esc(d.shard)}</span>` : ''}${d.config_key ? ` <span class="meta">· revert ${esc(d.config_key)}</span>` : ''}</div>
    <h3>Safety checks · plain code, not AI</h3>
    <ul class="checks">${checks.map(([t, ok]) => `<li class="${ok ? 'y' : 'n'}">${esc(t)}</li>`).join('')}</ul>
    ${issues.length ? `<div class="warn-box">${issues.map(esc).join('<br>')}</div>` : ''}
    <div class="btns">
      <button class="approve" id="approve" ${g.ok ? '' : 'disabled'}>${g.ok ? 'Approve fix' : 'Blocked: needs human review'}</button>
      <span class="meta">if a person took 1 hour: ${fmt$(hourCost)}</span>
    </div>
    <details class="truth"><summary>Answer key (simulated scenario)</summary><span class="mono">${esc(JSON.stringify(x.truth))}</span></details>`;
  const btn = $('approve');
  if (btn) btn.onclick = approve;
  logSys(`diagnosis in ${x.ms} ms → ${d.class} ${d.node || ''} → ${d.action}`);
  paintFlag();
  loadLedger();
});

es.addEventListener('approved', (e) => {
  const a = JSON.parse(e.data);
  S.stopped = true;
  pipe('human', 'done');
  $('burn').className = 'v mono stopped';
  chip('burnchip', 'stopped by approval', 'ok');
  $('sev').textContent = 'resolved';
  $('sev').className = 'sev ok';
  const box = document.createElement('div');
  box.className = 'done-box';
  box.innerHTML = a.action === 'monitor_only' || a.action === 'drain_node_at_checkpoint'
    ? `Approved. The job keeps running${a.node ? `; ${esc(a.node)} is swapped out at the next checkpoint` : ''}.`
    : `Approved. ${a.node ? esc(a.node) + ' cordoned, hot spare joined. ' : ''}${a.resume_step ? 'Job resuming from step ' + a.resume_step + '.' : 'Job resuming.'}`;
  $('vbody').appendChild(box);
  logSys(`human approved: ${a.action}`);
});

async function approve() {
  const r = await api('/api/approve');
  if (r.error) alert(r.error);
  $('approve').disabled = true;
}

$('race').onclick = async () => {
  const out = $('race-out');
  out.innerHTML = '<div class="lane"><span class="pulse">Racing the same diagnosis…</span></div>';
  const r = await api('/api/race');
  if (r.error) { out.innerHTML = `<div class="lane">${esc(r.error)}</div>`; return; }
  const lanes = [r.fast, r.std];
  const ok = lanes.filter((l) => !l.error);
  const best = Math.min(...ok.map((l) => l.ms));
  const worst = Math.max(...ok.map((l) => l.ms));
  out.innerHTML = lanes.map((l) => `<div class="lane ${l.ms === best && !l.error ? 'win' : ''}">
      <div class="meta">${esc(l.lane)} · ${esc(short(l.model))}${r.recorded ? ' · rec' : ''}</div>
      <div class="t">${l.error ? 'error' : (l.ms / 1000).toFixed(2) + ' s'}</div>
      <div class="bar"><i style="width:${l.error ? 0 : Math.round((l.ms / worst) * 100)}%"></i></div>
      <div class="meta" style="margin-top:6px">${l.error ? esc(l.error) : `${esc(l.class)} ${esc(l.node || '')}`}</div></div>`).join('');
  S && (S.calls += 2, $('calls').textContent = S.calls);
  loadLedger();
};

async function loadLedger() {
  const rows = await api('/api/ledger');
  if (!rows.length) return;
  $('ledger').innerHTML = rows.slice().reverse().map((r) => `<tr><td>${esc(r.role)}</td><td>${esc(short(r.model || r.asked))}${r.asked === 'auto' ? ' <span class="muted">(auto)</span>' : ''}</td><td class="r">${r.ms}</td><td class="r">${r.ok ? (r.in + r.out).toLocaleString() : esc(r.error)}</td></tr>`).join('');
  const models = new Set(rows.map((r) => short(r.model)));
  chip('callchip', `Nexus Auto → ${models.size} model${models.size === 1 ? '' : 's'}`, 'lime');
}

function countCall() {
  if (!S) return;
  S.calls++;
  $('calls').textContent = S.calls;
}
function chip(id, text, cls) {
  const c = $(id);
  c.textContent = text;
  c.className = 'chip' + (cls ? ' ' + cls : '');
}

function paintHeat(n, stalled) {
  const silent = new Set(n.silent || []);
  const allIdle = silent.has('ALL NODES (job not stepping)') || stalled;
  const slow = new Set((n.slowGpus || []).map(([node, g]) => `${node}/${g}`));
  for (const c of heat.children) {
    const k = `${c.dataset.n}/${c.dataset.g}`;
    let cls = '';
    if (allIdle) cls = 'idle';
    else if (silent.has(c.dataset.n)) cls = 'dead';
    else if (slow.has(k)) cls = 'slow';
    c.className = cls;
  }
  paintFlag();
}
function paintFlag() {
  if (!S?.flagged) return;
  for (const c of heat.children) {
    if (c.dataset.n !== S.flagged) continue;
    c.classList.add('nodeflag');
    if (S.flaggedGpu === null || +c.dataset.g === S.flaggedGpu) {
      c.classList.add(S.flaggedGpu === null ? 'nodeflag' : 'flag');
      if (S.flaggedGpu !== null && !S.stopped) c.classList.add('dead');
    }
  }
}

function logLine(l) {
  const log = $('log');
  const div = document.createElement('div');
  div.className = l.routine ? 'routine' : 'hot' + (l.src === 'kernel' ? ' k' : '');
  div.textContent = `${l.node.padEnd(13)} ${l.text}`;
  div.dataset.text = l.text;
  log.appendChild(div);
  while (log.children.length > 500) log.removeChild(log.firstChild);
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
  const f = (now) => {
    if (S?.stopped) return;
    const p = Math.min(1, (now - t0) / 950);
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
    chip('ttdchip', 'reading…', 'warn');
    sw = requestAnimationFrame(f);
  };
  sw = requestAnimationFrame(f);
}
