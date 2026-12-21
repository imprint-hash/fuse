# Fuse

**When a 1,024-GPU training run breaks, Fuse names the root cause in about 1 second and proposes the safe fix. A human approves it.**

A training job on 1,024 H100s costs about **$42 a minute**. One bad GPU, one bad cable or one bad data file stops the whole job, and every rank's logs fill with errors at once. Most of those errors are symptoms. An engineer has to dig through thousands of lines a minute to find the one line that matters, while the meter runs.

Fuse reads the whole log stream as it lands, finds the first real cause, and puts a fix in front of a human with the evidence lines attached.

Built for the Fireworks Ultra-fast Buildathon (Indie track, open-weight models only), on **Fireworks Nexus Auto**.

**Try it: https://fuse-gpu.vercel.app** · live calls to Fireworks from the website (capped per visitor; it falls back to a recorded live run when the cap is hit) · or run it locally with your own key.

![Fuse control room](docs/fuse.png)

## Who it's for

The on-call engineer for large training runs, at GPU clouds, AI labs and companies that train their own models. The buyer is the team paying for the GPU hours.

## Results (36 simulated incidents, 12 failure types)

| | Correct (cause + node + fix) | Wrong fix a human could approve | Typical time |
|---|---|---|---|
| **Fuse, Nexus Auto** | **36 / 36** | **0** | **1.2 s** (p95 1.9 s) |
| Fuse, DeepSeek V4.1 Flash Ultra-fast only | 36 / 36 | 0 | **0.8 s** (p95 1.8 s) |
| Fuse, DeepSeek V4.1 Flash standard only | 36 / 36 | 0 | 1.8 s (p95 3.1 s) |
| Rule book (what alert rules do today) | 13 / 36 | 0 (guard blocks them) | instant, but wrong |

**How the eval works.** Each case is one scenario from `lib/sim.js` with a hidden answer (cause, node, GPU, fix, and for data failures the shard and checkpoint). Fuse sees the logs up to 20 seconds after the failure, the same bundle the live app sends. The answer key is never in the prompt. A case is correct only if cause, node and fix all match (and the shard and checkpoint for data failures). "Wrong but approvable" means the answer was wrong and the guard still let it through. An empty or broken reply counts as wrong and is blocked by the guard. Per-case outputs, models and latency are in `eval/results/*.json`.

**Held-out test, damaged logs.** New seeds that were never used while writing the prompt, with 15% of lines lost, 10% duplicated, and lines shuffled within each 10-second window (the "incomplete data" case):

| | Correct | Right node | Wrong but approvable | Typical time |
|---|---|---|---|---|
| **Fuse, Nexus Auto** | **30 / 36 (83%)** | 33 / 36 | 3 (see below) | 1.7 s (p95 5.3 s) |
| Rule book | 14 / 36 (39%) | | 0 | |

Honest notes on the misses: in all 3 approvable misses the line naming the exact fault had been deleted from the logs, and Fuse still picked the right node and a safe fix (cordon, or a rollback). The other 3 got no usable answer (one network error, two empty replies) and the guard blocked them, so nothing could be approved.

Reproduce: `npm test` (17 tests), `npm run eval`, `npm run eval:messy` (needs a Fireworks key) and `npm run eval:rules` (no key). Full per-case output is saved in `eval/results/`.

Where rules fail and Fuse does not:
- **A harmless warning fires first.** Real clusters always have one (a memory row remap, a link flap that recovered). Rules blame it. Fuse notes it, keeps the job running and keeps watching.
- **A cable fails on one node.** Twenty other nodes log "error from peer". Rules blame the noisiest node. Fuse follows the peer address back to the node whose own port went down.
- **One GPU overheats.** No error at all, the whole job is just 22% slower. Fuse spots the slow GPU in the perf table and the dead fan on its node.
- **Loss blows up.** Rules can roll back but cannot say which data file to skip. Fuse names the shard opened right before the spike.
- **Out of memory everywhere.** It looks like hardware. Fuse links it to the config change two minutes earlier.

## How it works

```
1,024 ranks ── ~180 log lines / 10 s ──▶ plain-code filter ──▶ fast model watches ──▶ diagnoser ──▶ guard ──▶ human approves
                                         drops ~97% routine     (Nexus Auto)          (Nexus Auto)   plain code
                                         builds perf table
```

1. **Filter (plain code).** Drops routine lines (healthy perf, NCCL setup, DCGM OK) and turns 128 per-node perf lines into a small table: slow GPUs, silent nodes. It never decides the cause.
2. **Watch (fast model).** Reads every tick's non-routine lines and flags anything odd the tripwires miss.
3. **Diagnose (Nexus Auto).** Gets about 150 lines plus the perf table and the checkpoint list, and returns the root cause, the node and GPU, up to 3 evidence line ids, one action from an allowed list, and a confidence score.
4. **Guard (plain code).** Before anyone can click approve, it checks:
   - every evidence line really exists in the stream;
   - the node and GPU exist, and the evidence comes from that node;
   - the action is on the allowed list and is an approved fix for that cause in a fixed playbook (a dead GPU is cordoned, not reset; storage problems never cordon GPU nodes; a harmless Xid 63 never stops a job);
   - the resume step is a real saved checkpoint;
   - confidence is at least 0.6.

   If any check fails, the button is blocked and a human must review.
5. **No action, no stop.** A "harmless, keep watching" verdict is logged as a note and Fuse keeps watching, so a harmless warning can't hide a real failure that comes later.
6. **If the model is down**, Fuse falls back to the rule book, says so on screen, and the guard still applies.

### Why ultra-fast matters here

- **Every second is money.** At $42.67/min, ultra-fast answers in 0.8 s against 1.8 s for the standard model (p50), and the p95 gap is bigger (1.8 s against 3.1 s). The real win is diagnosing before the 60-second NCCL watchdog even fires, instead of an engineer spending an hour.
- **It reads all the time, not once.** The watcher runs every 10 seconds of cluster time on every job. Only fast, cheap models make that affordable.
- **Nexus Auto routes by difficulty.** In our latest eval run it sent 30 of 36 diagnoses to DeepSeek V4.1 Flash Ultra-fast and 6 harder ones to GLM 5.3. The split changes a little run to run.

## Run it

Needs Node 22+ and, for live calls, a Fireworks API key (a Nexus key works). No npm packages. Without a key it runs in rule-book mode; the website needs nothing.

```bash
git clone https://github.com/imprint-hash/fuse && cd fuse
export FIREWORKS_API_KEY=fw_...        # or put it in ~/.secrets/fireworks.txt
npm start                              # http://localhost:4317
```

Click a failure at the top. The replay runs at 10x (1 s on screen = 10 s of cluster time). Watch the money counter, the cluster map and the log flood. When the diagnosis appears, check the evidence and safety checks, then click **Approve fix**. **Race: Ultra-fast vs Standard** runs the same diagnosis on both models side by side.

Without a key, Fuse runs in rule-book mode so you can still see the flow.

```bash
npm run eval          # 36 cases on Nexus Auto
npm run eval -- --model deepseek-v4p1-flash-1214-ultrafast
npm run eval:rules    # rule-book baseline, no key needed
```

## What is real and what is simulated

- **Simulated:** the cluster and the failures. No one can crash a real 1,024-GPU job on demand for a demo. The simulator (`lib/sim.js`) writes log lines in the real formats: NVIDIA driver Xid messages (79, 48, 74, 119, 63), NCCL watchdog and IB warnings, Mellanox link events, PyTorch OOM and elastic errors, DCGM health, NFS and ENOSPC errors. Every case has a known answer, which you can see in the "Answer key" drawer.
- **Real:** every model call (Fireworks, model `auto`), the latency and token numbers, the guard and the eval.
- **The website** (fuse-gpu.vercel.app) runs the same engine in your browser. In live mode it sends Fuse's prompts to a small Vercel function (`api/llm.js`) that holds the Fireworks key; only Fuse's own prompts are accepted, output is capped, and each visitor gets 60 calls an hour. If live is off or the cap is hit, it replays the answers Nexus Auto gave in a recorded live run (`scripts/record.js` → `public/recorded.json`) and the header says REPLAY.
- **Honest limits:** the test cases come from one simulator written for this project. The diagnoser prompt contains a short runbook (the kind of notes an infra team already keeps). Real clusters will produce failures it has not seen; that is why the guard and human approval exist.

## Business

- **Who pays:** GPU clouds, AI labs and enterprises running their own training (the infra and ML-platform teams).
- **Price:** per GPU per month (for example $2/GPU/month, so $2,048/month for a 1,024-GPU cluster).
- **Savings maths (an estimate, not a measured customer result):** 1,024 GPUs × $2.50/GPU-hour = $2,560/hour = $42.67/min while the job is stalled. If Fuse shortens diagnosis from X minutes to under 1 minute, it saves about $42.67 × X. We have not measured X on a real team; that is the first thing a design-partner pilot would measure.
- **Next:** read-only connectors for Slurm/Kubernetes, DCGM and job logs; then actions through the scheduler's API behind the same guard and approval.

## How we used Fireworks Nexus

- **Building:** we ran Claude Code through Fireworks Nexus (`nexus claude`, model `auto`, open-weight models only) to write the guard test suite in `test/guard.test.js` (12 tests, all passing). The rest of the code was written with Claude Code as well; the Nexus Usage screenshot in our submission shows the build-week tokens.
- **Running:** every model call in Fuse goes to `https://api.fireworks.ai/inference/v1` with `model: "auto"`. The routing table on screen shows which model Nexus picked for each step, the latency and the tokens.
- **Measuring:** the eval runs the same 36 cases on Nexus Auto, Ultra-fast and standard to show the speed and accuracy trade-off.

## AI assistance disclosure

This project was built with AI coding assistants (Claude Code, with model calls routed through Fireworks Nexus). The idea, the scenario design and the product decisions are ours. All code was written during the buildathon week.

## Files

```
server.js          live replay, watch/diagnose loop, SSE to the UI
lib/sim.js         cluster + failure simulator (real log formats, labelled answers)
lib/signals.js     plain-code filter, tripwires, perf table
lib/fuse.js        prompts, diagnoser, guard, rule-book baseline, scoring
lib/llm.js         tiny Fireworks client + routing ledger
public/            control-room UI (no framework)
lib/engine.js      the watch/diagnose/guard loop (shared by server, website and recorder)
lib/core.js        bundle, guard, playbook, rule book, scoring (pure JS)
scripts/record.js  records one live run of every demo for the website
eval/run.js        36-case evaluation (+ --messy held-out, damaged logs)
test/robustness.test.js  model down, garbage reply, invented node, slow model, harmless-then-real
test/guard.test.js 12 safety-check tests (written through Nexus)
```

MIT licence.
