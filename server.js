// Fuse server: replays a cluster scenario as a live log stream, runs the watcher and
// diagnoser on Fireworks (model "auto" = Nexus Auto), and pushes everything to the UI over SSE.
// Zero dependencies. Node 22+.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
import { costPerMinute } from './lib/sim.js';
import { watch, diagnose } from './lib/fuse.js';
import { createRun, demoList, DEMOS } from './lib/engine.js';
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

function stopRun() {
  if (run) run.stop();
}

function startRun(kind, { rulesOnly = false } = {}) {
  stopRun();
  const live = !!KEY && !rulesOnly;
  run = createRun({
    kind,
    tickMs: TICK_MS,
    send,
    models: MODELS,
    mode: live ? 'live' : 'rules',
    watchFn: live ? (fresh) => watch(fresh) : null,
    diagnoseFn: live ? (bundle) => diagnose(bundle) : null,
  });
}

async function race() {
  // Same diagnosis prompt, ultra-fast vs. standard, at the same time.
  if (!run) return { error: 'Start a scenario first' };
  if (!KEY) return { error: 'No Fireworks key set' };
  const bundle = run.bundle();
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
    res.write(`event: hello\ndata: ${JSON.stringify({ live: !!KEY, models: MODELS, scenarios: demoList() })}\n\n`);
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
    if (!run) return json(res, 400, { error: 'nothing to approve' });
    const out = run.approve();
    return json(res, out.ok ? 200 : 409, out);
  }
  if (req.method === 'POST' && url.pathname === '/api/race') return json(res, 200, await race());
  if (url.pathname === '/api/ledger') return json(res, 200, ledger.slice(-60));
  if (url.pathname === '/api/health') return json(res, 200, { ok: true, live: !!KEY, models: MODELS });
  // static
  const file = url.pathname === '/' ? '/index.html' : url.pathname;
  if (file.includes('..')) return json(res, 400, { error: 'bad path' });
  const LIB = ['/lib/sim.js', '/lib/signals.js', '/lib/core.js', '/lib/engine.js'];
  try {
    const body = await readFile(LIB.includes(file) ? join(import.meta.dirname, file) : join(PUBLIC, file));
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
