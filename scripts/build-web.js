// Builds the static website (replay mode) into dist/ for Vercel.
import { cpSync, mkdirSync, rmSync } from 'node:fs';
const root = new URL('../', import.meta.url);
const dist = new URL('../dist/', import.meta.url);
rmSync(dist, { recursive: true, force: true });
cpSync(new URL('public/', root), dist, { recursive: true });
mkdirSync(new URL('lib/', dist), { recursive: true });
for (const f of ['sim.js', 'signals.js', 'core.js', 'engine.js']) cpSync(new URL(`lib/${f}`, root), new URL(`lib/${f}`, dist));
console.log('built dist/');
