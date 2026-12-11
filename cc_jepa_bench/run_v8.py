"""CC-JEPA v8.0 — Hierarchical Submap SLAM: 5-seed прогон (Empty-8x8 + FourRooms)."""

from __future__ import annotations

import os
import sys
import time
import tracemalloc

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.bench_minigrid import (
    make_env,
    obs_vec,
    SEEDS,
    MAX_EPISODES,
    HORIZON,
    TARGET,
    EPS_DECAY,
)
from cc_jepa_bench.v8_hierarchical import V8Agent

ENVS = ["MiniGrid-Empty-8x8-v0", "MiniGrid-FourRooms-v0"]


def run_agent(agent, env, max_ep, label, seed=None):
    import random
    import numpy as np
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    succ = []
    reached = None
    t0 = time.perf_counter()
    tracemalloc.start()
    for ep in range(1, max_ep + 1):
        eps = max(0.05, EPS_DECAY ** (ep - 1))
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        o = obs_vec(obs["image"])
        agent.reset()
        ep_r = 0.0
        for _ in range(HORIZON):
            a = agent.act(o, eps)
            prev_pos = tuple(env.unwrapped.agent_pos)
            obs2, r, term, trunc, _ = env.step(a)
            moved = tuple(env.unwrapped.agent_pos) != prev_pos
            o2 = obs_vec(obs2["image"])
            agent.step_update(o, a, o2, r, moved)
            o = o2
            ep_r += r
            if term:
                break
        succ.append(1.0 if ep_r > 0 else 0.0)
        if reached is None and len(succ) >= 50:
            if sum(succ[-50:]) / 50 >= TARGET:
                reached = ep
        if ep % 100 == 0:
            print(f"  [{label}] ep={ep} sr={sum(succ[-50:])/50:.3f}", flush=True)
    cur_kb, peak_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall = time.perf_counter() - t0
    final_sr = sum(succ[-50:]) / 50 if succ else 0.0
    return {
        "reached": reached,
        "wall": wall,
        "sr": final_sr,
        "protos": len(agent.protos),
        "l1_cells": sum(len(c) for c in agent.proto_cells.values()),
        "l2_nodes": agent.inst_count,
        "l2_edges": len(agent.portal_edges),
        "ports": sum(len(p) for p in agent.proto_ports.values()),
        "peak_kb": peak_kb,
        "steady_kb": cur_kb,
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v8.0")
    os.makedirs(out_dir, exist_ok=True)

    lines = ["# CC-JEPA v8.0 — Hierarchical Submap SLAM (без метрической карты)",
             "",
             "Память: L1-прототипы модулей (канонический слайсинг + Persistence Filter "
             "λ) + L2-граф порталов. Навигация: goal-seeking → микро-волна/NBV → "
             "островной фронт. Без глобальных координат и obs['direction'].",
             f"Железо: RTX 5070 Ti, PyTorch {torch.__version__}, seeds={SEEDS}",
             f"Горизонт/эпизоды: {MAX_EPISODES}", ""]

    for env_name in ENVS:
        lines.append(f"## {env_name}")
        lines.append("| seed | SR (last 50) | protos | L1 cells | L2 nodes | L2 edges | ports | RAM peak(MB) | wall(s) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        sr_list, p_list, l1_list, l2n_list, l2e_list, port_list, ram_list, walls = [], [], [], [], [], [], [], []
        for seed in SEEDS:
            env = make_env(env_name)
            agent = V8Agent()
            r = run_agent(agent, env, MAX_EPISODES, f"CC-JEPA-v8.4 {env_name}", seed=seed)
            sr_list.append(r["sr"])
            p_list.append(r["protos"])
            l1_list.append(r["l1_cells"])
            l2n_list.append(r["l2_nodes"])
            l2e_list.append(r["l2_edges"])
            port_list.append(r["ports"])
            ram_list.append(r["peak_kb"] / 1024.0)
            walls.append(r["wall"])
            lines.append(f"| {seed} | {r['sr']:.3f} | {r['protos']} | {r['l1_cells']} "
                         f"| {r['l2_nodes']} | {r['l2_edges']} | {r['ports']} | "
                         f"{r['peak_kb']/1024.0:.2f} | {r['wall']:.1f} |")
            print(f"[{env_name} seed={seed}] sr={r['sr']:.3f} protos={r['protos']} "
                  f"L1={r['l1_cells']} L2n={r['l2_nodes']} L2e={r['l2_edges']} "
                  f"ports={r['ports']} RAM={r['peak_kb']/1024.0:.1f}MB wall={r['wall']:.1f}",
                  flush=True)
        ts = torch.tensor(sr_list, dtype=torch.float32)
        tp = torch.tensor(p_list, dtype=torch.float32)
        tl = torch.tensor(l1_list, dtype=torch.float32)
        t2n = torch.tensor(l2n_list, dtype=torch.float32)
        t2e = torch.tensor(l2e_list, dtype=torch.float32)
        tport = torch.tensor(port_list, dtype=torch.float32)
        tr = torch.tensor(ram_list, dtype=torch.float32)
        lines.append(f"| **mean±std** | {ts.mean():.3f}±{ts.std():.3f} | {tp.mean():.0f} | "
                     f"{tl.mean():.0f} | {t2n.mean():.0f} | {t2e.mean():.0f} | "
                     f"{tport.mean():.0f} | {tr.mean():.1f} | {sum(walls)/len(walls):.1f} |")
        lines.append("")

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
