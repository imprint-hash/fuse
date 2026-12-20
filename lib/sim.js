// Fuse cluster simulator.
// Produces realistic logs for a 1,024-GPU training job (128 nodes x 8 GPUs) and
// injects one failure. Log formats follow real NVIDIA driver (Xid), NCCL,
// PyTorch, Mellanox and DCGM output. Every scenario carries a ground-truth label
// so the evaluation can score Fuse honestly.

export const NODES = 128;
export const GPUS = 8;
export const RANKS = NODES * GPUS;
export const PRICE_PER_GPU_HR = 2.5; // USD, typical H100 on-demand price
export const TICK_SECONDS = 10; // each tick is 10 s of cluster time
export const JOB = 'atlas-70b-pretrain';

const PCI = ['0000:18:00', '0000:2a:00', '0000:3a:00', '0000:5d:00', '0000:9a:00', '0000:ab:00', '0000:ba:00', '0000:db:00'];
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const DAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];

export const CLASSES = {
  gpu_fell_off_bus: { action: 'cordon_node_resume', label: 'GPU fell off the bus (Xid 79)' },
  gpu_ecc_dbe: { action: 'cordon_node_resume', label: 'Uncorrectable memory error (Xid 48)' },
  nvlink_fatal: { action: 'cordon_node_resume', label: 'NVLink fatal error (Xid 74)' },
  gsp_timeout: { action: 'reset_gpu_resume', label: 'GPU firmware timeout (Xid 119)' },
  ib_link_down: { action: 'cordon_node_resume', label: 'InfiniBand link down' },
  thermal_straggler: { action: 'drain_node_at_checkpoint', label: 'Overheating GPU slows the whole job' },
  bad_data_shard: { action: 'rollback_skip_shard', label: 'Bad data shard blew up the loss' },
  checkpoint_disk_full: { action: 'free_checkpoint_storage', label: 'Checkpoint storage full' },
  oom_after_config_change: { action: 'revert_config', label: 'Out of memory after a config change' },
  storage_hang: { action: 'page_storage_oncall', label: 'Shared storage stopped answering' },
  row_remap_pending: { action: 'monitor_only', label: 'Memory row remap pending (harmless now)' },
  healthy: { action: 'monitor_only', label: 'Healthy' },
};

export const ACTIONS = {
  cordon_node_resume: 'Cordon the node, swap in a hot spare, resume from the last checkpoint',
  reset_gpu_resume: 'Reset the one GPU, then resume from the last checkpoint',
  drain_node_at_checkpoint: 'Keep running; swap the node out at the next checkpoint',
  rollback_skip_shard: 'Roll back to the last good checkpoint and skip the bad data shard',
  free_checkpoint_storage: 'Free checkpoint storage (prune old checkpoints), then resume',
  revert_config: 'Revert the config change, then resume',
  page_storage_oncall: 'Page the storage on-call; do not touch the GPU nodes',
  monitor_only: 'No action now; keep watching',
};

export function nodeName(i) {
  return `gpu-node-${String(i).padStart(3, '0')}`;
}
export function nodeIp(i) {
  return `10.20.${Math.floor(i / 64) + 1}.${(i % 64) + 10}`;
}

function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pad(n, w = 2) {
  return String(n).padStart(w, '0');
}

export function stamp(ms) {
  const d = new Date(ms);
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
}
function dmesgStamp(ms) {
  const d = new Date(ms);
  return `${DAYS[d.getUTCDay()]} ${MONTHS[d.getUTCMonth()]} ${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())} ${d.getUTCFullYear()}`;
}
function glogStamp(ms) {
  const d = new Date(ms);
  return `${pad(d.getUTCMonth() + 1)}${pad(d.getUTCDate())} ${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}.${pad(d.getUTCMilliseconds(), 3)}`;
}

/**
 * Build one scenario.
 * @returns {{ id, kind, seed, ticks: Array<Array<{t:number, node:string, src:string, text:string}>>, failTick:number, label:object, meta:object }}
 */
export function buildScenario(opts = {}) {
  const { kind = 'gpu_fell_off_bus', seed = 1, node, gpu, ticks = 24, failTick = 8, noise = 1 } = opts;
  const r = rng(seed * 7919 + kind.length * 104729);
  const pick = (arr) => arr[Math.floor(r() * arr.length)];
  const N = node ?? Math.floor(r() * NODES);
  const G = gpu ?? Math.floor(r() * GPUS);
  const rankOf = (n, g) => n * GPUS + g;
  const t0 = Date.UTC(2026, 11, 20, 23, 30, 0) + Math.floor(r() * 3600) * 1000;
  const step0 = 41180 + Math.floor(r() * 300);
  const ckptEvery = 500;
  const lastCkpt = Math.floor(step0 / ckptEvery) * ckptEvery;
  const checkpoints = [lastCkpt - 1500, lastCkpt - 1000, lastCkpt - 500, lastCkpt];
  const shards = Array.from({ length: ticks + 2 }, (_, i) => 7700 + i * 3 + Math.floor(r() * 3));
  const badShard = shards[failTick]; // the shard opened in the same tick, just before the first bad step
  const pid = 48000 + Math.floor(r() * 900);
  const baseStep = 2.31;

  // Who is affected, for the perf lines.
  let stragglerFactor = 1;
  const out = [];
  let step = step0;
  let loss = 1.84 + r() * 0.05;
  let stalled = false;
  let crashed = false;
  let label = { class: kind, node: null, gpu: null, action: CLASSES[kind].action, step: null, shard: null, config_key: null };

  if (['gpu_fell_off_bus', 'gpu_ecc_dbe', 'nvlink_fatal', 'gsp_timeout', 'thermal_straggler', 'row_remap_pending'].includes(kind)) {
    label.node = nodeName(N);
    label.gpu = G;
  }
  if (kind === 'ib_link_down') label.node = nodeName(N);
  if (kind === 'bad_data_shard') {
    label.step = lastCkpt;
    label.shard = `shard-${String(badShard).padStart(6, '0')}`;
  }
  if (kind === 'oom_after_config_change') label.config_key = 'seq_len';
  if (['gpu_fell_off_bus', 'gpu_ecc_dbe', 'nvlink_fatal', 'gsp_timeout', 'ib_link_down', 'checkpoint_disk_full', 'oom_after_config_change'].includes(kind)) label.step = lastCkpt;

  const configTick = Math.max(1, failTick - 3);
  const distractors = ['xid63', 'nccl_retry', 'warm_gpu'];
  let distractor = opts.distractor !== undefined ? opts.distractor : (r() < 0.75 ? distractors[Math.floor(r() * 3)] : null);
  if (kind === 'row_remap_pending' && distractor === 'xid63') distractor = 'warm_gpu'; // keep the answer unambiguous
  let DN = Math.floor(r() * NODES);
  if (DN === N) DN = (DN + 17) % NODES;
  const distractTick = Math.max(1, failTick - 2 - Math.floor(r() * 3));
  label.distractor = distractor;

  for (let k = 0; k < ticks; k++) {
    const lines = [];
    const T = t0 + k * TICK_SECONDS * 1000;
    const at = (off = 0) => T + Math.floor(off);
    const push = (off, node, src, text) => lines.push({ t: at(off), node, src, text });
    const failed = k >= failTick;

    // ---- training log from rank 0 -------------------------------------------------
    if (kind === 'oom_after_config_change' && k === configTick) {
      push(50, nodeName(0), 'train', `[${stamp(at(50))}] config: run atlas-70b-r14 reloaded from deploy 7f3a2c1; seq_len 8192 -> 16384, micro_batch 2 -> 2, activation_checkpointing true -> false`);
    }
    if (kind === 'bad_data_shard' && !crashed) {
      push(20, nodeName(0), 'data', `[${stamp(at(20))}] dataloader: rank 0 opened s3://atlas-corpus/v7/shard-${String(shards[k]).padStart(6, '0')}.parquet (1.9 GB, 412k docs)`);
    } else if (!stalled && !crashed && r() < 0.35) {
      push(20, nodeName(0), 'data', `[${stamp(at(20))}] dataloader: rank 0 opened s3://atlas-corpus/v7/shard-${String(shards[k]).padStart(6, '0')}.parquet (1.9 GB, 409k docs)`);
    }

    let stepTime = baseStep * stragglerFactor + (r() - 0.5) * 0.04;
    if (!stalled && !crashed) {
      let gn = 0.38 + r() * 0.08;
      let ls = (loss -= 0.0008 + r() * 0.0006);
      let note = '';
      if (kind === 'bad_data_shard' && failed) {
        const j = k - failTick;
        if (j === 0) { ls = 6.71; gn = 41.8; }
        else if (j === 1) { ls = 13.24; gn = 905.3; }
        else { ls = NaN; gn = Infinity; }
      }
      const lsTxt = Number.isNaN(ls) ? 'nan' : ls.toFixed(4);
      const gnTxt = gn === Infinity ? 'inf' : gn.toFixed(3);
      const mfu = (41.2 / (stepTime / baseStep)).toFixed(1);
      const tps = (1.92 / (stepTime / baseStep)).toFixed(2);
      push(100, nodeName(0), 'train', `[${stamp(at(100))}] step ${step} | loss ${lsTxt} | grad_norm ${gnTxt} | lr 2.40e-04 | tok/s ${tps}M | step_time ${stepTime.toFixed(2)}s | mfu ${mfu}%${note}`);
      if (gn > 10 && gn !== Infinity) push(120, nodeName(0), 'train', `[${stamp(at(120))}] WARNING: grad_norm ${gnTxt} exceeds clip threshold 1.0, clipping (step ${step})`);
      if (Number.isNaN(ls)) {
        push(140, nodeName(0), 'train', `[${stamp(at(140))}] ERROR: non-finite loss detected at step ${step}; optimizer state contains inf/nan in 6144 tensors`);
        if (k - failTick >= 3) crashed = true;
      }
      step++;
    }

    // ---- checkpoint saves -------------------------------------------------------------
    if (kind === 'checkpoint_disk_full' && k === failTick) {
      const s = lastCkpt + 500;
      push(300, nodeName(0), 'train', `[${stamp(at(300))}] checkpoint: saving step ${s} to /ckpt/atlas-70b/step-${s} (expected 1.31 TB)`);
      for (let i = 0; i < 6; i++) {
        const rk = Math.floor(r() * RANKS);
        push(2400 + i * 90, nodeName(Math.floor(rk / GPUS)), 'train', `[rank${rk}]: OSError: [Errno 28] No space left on device: '/ckpt/atlas-70b/step-${s}/model_${String(rk).padStart(5, '0')}-of-01024.pt'`);
      }
      push(3100, 'ckpt-fs-01', 'storage', `ckpt-fs-01: /export/ckpt usage 99.8% (1.996 PB of 2.000 PB), 7 checkpoints retained (oldest step-${checkpoints[0] - 1500})`);
      crashed = true;
    }

    // ---- per-node perf lines (the flood) ---------------------------------------------
    if (!stalled && !crashed) {
      for (let n = 0; n < NODES; n++) {
        if (n === N && (kind === 'gpu_fell_off_bus' || kind === 'gsp_timeout') && failed) continue;
        const fb = [];
        for (let g = 0; g < GPUS; g++) {
          let v = 2040 + (r() - 0.5) * 40;
          if (kind === 'thermal_straggler' && failed && n === N && g === G) v *= 1.24;
          fb.push(Math.round(v));
        }
        let wait = Math.round((stepTime - 2.04) * 1000 + (r() - 0.5) * 20);
        if (kind === 'thermal_straggler' && failed && n === N) wait = Math.round(60 + r() * 20);
        push(200 + n * 3, nodeName(n), 'perf', `[perf] ${nodeName(n)} step ${step - 1} fwd_bwd_ms=[${fb.join(',')}] allreduce_wait_ms=${Math.max(40, wait)}`);
      }
    }

    // ---- background noise -----------------------------------------------------------
    const noiseCount = Math.round((40 + r() * 20) * noise);
    for (let i = 0; i < noiseCount; i++) {
      const n = Math.floor(r() * NODES);
      const g = Math.floor(r() * GPUS);
      const rk = rankOf(n, g);
      const roll = r();
      if (roll < 0.45) {
        const ch = pad(Math.floor(r() * 32));
        push(r() * 9000, nodeName(n), 'nccl', `${nodeName(n)}:${pid + g}:${pid + 700 + g} [${g}] NCCL INFO Channel ${ch}/0 : ${rk}[${g}] -> ${(rk + 1) % RANKS}[${(g + 1) % GPUS}] via P2P/CUMEM/read`);
      } else if (roll < 0.75) {
        const temp = 61 + Math.floor(r() * 14);
        push(r() * 9000, nodeName(n), 'dcgm', `DCGM: ${nodeName(n)} GPU${g} temp=${temp}C power=${590 + Math.floor(r() * 90)}W sm_clock=1980MHz clocks_event_reasons=None xid=0`);
      } else if (roll < 0.85) {
        push(r() * 9000, nodeName(n), 'kernel', `[${dmesgStamp(at(r() * 9000))}] perf: interrupt took too long (${2500 + Math.floor(r() * 900)} > ${2490}), lowering kernel.perf_event_max_sample_rate to ${48000 + Math.floor(r() * 1000)}`);
      } else if (roll < 0.93) {
        push(r() * 9000, nodeName(n), 'nccl', `${nodeName(n)}:${pid + g}:${pid + 700 + g} [${g}] NCCL INFO NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_3:1/IB [2]mlx5_4:1/IB [3]mlx5_5:1/IB ; OOB ibp24s0:${nodeIp(n)}<0>`);
      } else {
        // Scary-looking but harmless: transient retry that recovers.
        push(r() * 9000, nodeName(n), 'nccl', `${nodeName(n)}:${pid + g}:${pid + 700 + g} [${g}] NCCL INFO NET/IB : retrying ibv_post_send (attempt 1/7), recovered after 3 ms`);
      }
    }

    // ---- background distractor: real clusters always have an unrelated warning somewhere ----
    if (distractor && k === distractTick) {
      const dn = nodeName(DN);
      const dg = (G + 3) % GPUS;
      if (distractor === 'xid63') {
        push(3300, dn, 'kernel', `[${dmesgStamp(at(3300))}] NVRM: Xid (PCI:${PCI[dg]}): 63, pid=${pid + dg}, name=python, Row Remapper: New row (0x000000000a1f3380) is marked for remapping, reset gpu to activate.`);
      } else if (distractor === 'nccl_retry') {
        push(3300, dn, 'nccl', `${dn}:${pid + dg}:${pid + 700 + dg} [${dg}] NCCL WARN NET/IB : Got async event : port error (port 1), link flapped and recovered in 180 ms`);
      } else if (distractor === 'warm_gpu') {
        push(3300, dn, 'dcgm', `DCGM: ${dn} GPU${dg} temp=86C power=640W sm_clock=1965MHz clocks_event_reasons=SW_POWER_CAP xid=0`);
      }
    }

    // ---- the failure itself ---------------------------------------------------------
    const nn = nodeName(N);
    const pci = PCI[G];
    const rk = rankOf(N, G);
    const j = k - failTick;
    if (failed) {
      switch (kind) {
        case 'gpu_fell_off_bus':
          if (j === 0) {
            push(4200, nn, 'kernel', `[${dmesgStamp(at(4200))}] NVRM: Xid (PCI:${pci}): 79, pid=${pid + G}, name=python, GPU has fallen off the bus.`);
            push(4210, nn, 'kernel', `[${dmesgStamp(at(4210))}] NVRM: GPU at PCI:${pci}: GPU-${(seed * 2654435761 >>> 0).toString(16)}-7c1e-4d2a-9b1e-${pad(N, 3)}${G}a0f31`);
            push(4300, nn, 'dcgm', `DCGM: ${nn} GPU${G} status=UNREACHABLE (no response to health check)`);
            stalled = true;
          }
          break;
        case 'gpu_ecc_dbe':
          if (j === 0) {
            push(3100, nn, 'kernel', `[${dmesgStamp(at(3100))}] NVRM: Xid (PCI:${pci}): 48, pid=${pid + G}, name=python, An uncorrectable double bit error (DBE) has been detected on GPU in the framebuffer at partition 6, subpartition 0.`);
            push(3600, nn, 'train', `[rank${rk}]: RuntimeError: CUDA error: uncorrectable ECC error encountered`);
            push(3900, nn, 'train', `torch.distributed.elastic.multiprocessing.api: [ERROR] failed (exitcode: 1) local_rank: ${G} (pid: ${pid + G}) of binary: /usr/bin/python`);
            stalled = true;
          }
          break;
        case 'nvlink_fatal':
          if (j === 0) {
            push(2700, nn, 'kernel', `[${dmesgStamp(at(2700))}] NVRM: Xid (PCI:${pci}): 74, pid=${pid + G}, name=python, NVLink: fatal error detected on link 3(0x10000, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0)`);
            push(2900, nn, 'nccl', `${nn}:${pid + G}:${pid + 700 + G} [${G}] NCCL WARN Cuda failure 'an illegal memory access was encountered'`);
            stalled = true;
          }
          break;
        case 'gsp_timeout':
          if (j === 0) {
            push(5100, nn, 'kernel', `[${dmesgStamp(at(5100))}] NVRM: Xid (PCI:${pci}): 119, pid=${pid + G}, name=python, Timeout after 6s of waiting for RPC response from GPU${G} GSP! Expected function 76 (GSP_RM_CONTROL) (0x20802a02 0x8).`);
            push(5600, nn, 'dcgm', `DCGM: ${nn} GPU${G} nvidia-smi: Unable to determine the device handle for GPU${G}: ${pci}.0: Unknown Error`);
            stalled = true;
          }
          break;
        case 'ib_link_down':
          if (j === 0) {
            push(1800, nn, 'kernel', `[${dmesgStamp(at(1800))}] mlx5_core 0000:${pad(G * 17 % 99)}:00.0 ibp${24 + G * 17}s0: Link down`);
            push(1820, nn, 'kernel', `[${dmesgStamp(at(1820))}] mlx5_core 0000:${pad(G * 17 % 99)}:00.0: mlx5_port_module_event: Port module event[error]: module ${G}, Cable error, Bad or shorted cable/module`);
            stalled = true;
          }
          if (j >= 0 && j <= 3) {
            for (let i = 0; i < 10; i++) {
              const pn = Math.floor(r() * NODES);
              const pg = Math.floor(r() * GPUS);
              push(2500 + r() * 6000, nodeName(pn), 'nccl', `${nodeName(pn)}:${pid + pg}:${pid + 700 + pg} [${pg}] NCCL WARN NET/IB : Got completion from peer ${nodeIp(N)}<${43000 + Math.floor(r() * 999)}> with error 12, opcode 0, len 0, vendor err 129 (Recv) localGid ::ffff:${nodeIp(pn)} remoteGid ::ffff:${nodeIp(N)}`);
            }
          }
          break;
        case 'thermal_straggler':
          if (j >= 0) {
            stragglerFactor = 1.22;
            // DCGM health is polled once a minute, so the throttle line shows up late.
            if (j >= 6) push(1500, nn, 'dcgm',`DCGM: ${nn} GPU${G} temp=${91 + (j % 3)}C power=${505 + j}W sm_clock=${1185 - j * 5}MHz clocks_event_reasons=HW_SLOWDOWN,HW_THERMAL_SLOWDOWN xid=0`);
            if (j === 0 || j === 3) push(700, nn, 'kernel', `[${dmesgStamp(at(700))}] ipmi: ${nn} chassis fan 4 reading 0 RPM (threshold 1200 RPM)`);
          }
          break;
        case 'oom_after_config_change':
          if (j === 0) {
            for (let i = 0; i < 9; i++) {
              const rr = Math.floor(r() * RANKS);
              const g = rr % GPUS;
              push(800 + i * 140, nodeName(Math.floor(rr / GPUS)), 'train', `[rank${rr}]: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.91 GiB. GPU ${g} has a total capacity of 79.10 GiB of which 1.02 GiB is free. Including non-PyTorch memory, this process has 78.06 GiB memory in use.`);
            }
            crashed = true;
          }
          break;
        case 'storage_hang':
          if (j === 0) stalled = true;
          if (j >= 0 && j < 5) {
            for (let i = 0; i < 5; i++) {
              const n = Math.floor(r() * NODES);
              push(1000 + r() * 8000, nodeName(n), 'kernel', `[${dmesgStamp(at(1000 + r() * 8000))}] nfs: server data-fs-02 not responding, still trying`);
            }
            push(6000, nodeName(0), 'data', `[${stamp(at(6000))}] dataloader: rank 0 still waiting for batch ${step} after ${(j + 1) * 10}.0s (prefetch queue empty)`);
          }
          break;
        case 'row_remap_pending':
          if (j === 0) {
            push(2200, nn, 'kernel', `[${dmesgStamp(at(2200))}] NVRM: Xid (PCI:${pci}): 63, pid=${pid + G}, name=python, Row Remapper: New row (0x00000000063cd020) is marked for remapping, reset gpu to activate.`);
            push(2400, nn, 'dcgm', `DCGM: ${nn} GPU${G} row_remap_pending=1 row_remap_failure=0 ecc_dbe_volatile=0 health=WARN`);
          }
          break;
        default:
          break;
      }
    }

    // After a hard stall, everyone's NCCL watchdog fires 60 s later (6 ticks).
    if ((stalled || crashed) && j === 6 && kind !== 'checkpoint_disk_full') {
      for (let i = 0; i < 40; i++) {
        const rr = Math.floor(r() * RANKS);
        push(500 + r() * 6000, nodeName(Math.floor(rr / GPUS)), 'nccl', `[rank${rr}]:[E${glogStamp(at(500 + r() * 6000))} ProcessGroupNCCL.cpp:616] [Rank ${rr}] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=${88000 + step}, OpType=ALLREDUCE, NumelIn=262144000, NumelOut=262144000, Timeout(ms)=60000) ran for 60043 milliseconds before timing out.`);
      }
    }

    lines.sort((a, b) => a.t - b.t);
    out.push(lines);
  }

  return {
    id: `${kind}-${seed}`,
    kind,
    seed,
    ticks: out,
    failTick,
    label,
    meta: { job: JOB, t0, step0, checkpoints, lastCkpt, nodes: NODES, gpusPerNode: GPUS, ranks: RANKS, pricePerGpuHr: PRICE_PER_GPU_HR, tickSeconds: TICK_SECONDS },
  };
}

export function costPerMinute() {
  return (RANKS * PRICE_PER_GPU_HR) / 60;
}
