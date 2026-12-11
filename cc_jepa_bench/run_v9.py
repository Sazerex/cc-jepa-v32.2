"""CC-JEPA v9.0 — Decoupled Hierarchical Exploration: 5-seed прогон."""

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
    make_env, obs_vec, SEEDS, MAX_EPISODES, HORIZON, TARGET, EPS_DECAY,
)
from cc_jepa_bench.v9_hierarchical import V9Agent

ENVS = ["MiniGrid-Empty-8x8-v0", "MiniGrid-FourRooms-v0"]


def run_agent(agent, env, max_ep, label, seed=None):
    import random
    import numpy as np
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
    succ = []
    steps_list = []
    reached = None
    t0 = time.perf_counter()
    tracemalloc.start()
    for ep in range(1, max_ep + 1):
        eps = max(0.05, EPS_DECAY ** (ep - 1))
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        o = obs_vec(obs["image"])
        agent.reset()
        ep_r = 0.0
        for s in range(HORIZON):
            a = agent.act(o, eps)
            prev_pos = tuple(env.unwrapped.agent_pos)
            obs2, r, term, trunc, _ = env.step(a)
            moved = tuple(env.unwrapped.agent_pos) != prev_pos
            o2 = obs_vec(obs2["image"])
            agent.step_update(o, a, o2, r, moved)
            o = o2
            ep_r += r
            if term:
                steps_list.append(s)
                break
        succ.append(1.0 if ep_r > 0 else 0.0)
        if reached is None and len(succ) >= 50:
            if sum(succ[-50:]) / 50 >= TARGET:
                reached = ep
        if ep % 100 == 0:
            print(f"  [{label}] ep={ep} sr={sum(succ[-50:])/50:.3f}", flush=True)
    _, peak_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall = time.perf_counter() - t0
    final_sr = sum(succ[-50:]) / 50 if succ else 0.0
    med = sorted(steps_list)[len(steps_list) // 2] if steps_list else -1
    return {
        "reached": reached, "wall": wall, "sr": final_sr, "med": med,
        "protos": len(agent.protos),
        "l1_cells": sum(len(c) for c in agent.proto_cells.values()),
        "l2_nodes": agent.inst_count,
        "l2_edges": len(agent.portal_edges),
        "peak_kb": peak_kb,
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v9.0")
    os.makedirs(out_dir, exist_ok=True)
    lines = ["# CC-JEPA v9.0 — Decoupled Hierarchical Exploration (search = recall)",
             "",
             "Микро-движение строго по G_island (без виртуальных узлов). Портал-приоритет, "
             "эпизодический L2 с Tabu, event-driven кэш.",
             f"PyTorch {torch.__version__}, seeds={SEEDS}, эпизоды={MAX_EPISODES}", ""]
    for env_name in ENVS:
        lines.append(f"## {env_name}")
        lines.append("| seed | SR | med steps | protos | L1 cells | L2n/L2e | RAM(MB) | wall(s) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        sr_list, med_list, l1_list, l2n_list, l2e_list, ram_list, walls = [], [], [], [], [], [], []
        for seed in SEEDS:
            env = make_env(env_name)
            agent = V9Agent()
            r = run_agent(agent, env, MAX_EPISODES, f"CC-JEPA-v9.5 {env_name}", seed=seed)
            sr_list.append(r["sr"]); med_list.append(r["med"])
            l1_list.append(r["l1_cells"]); l2n_list.append(r["l2_nodes"])
            l2e_list.append(r["l2_edges"]); ram_list.append(r["peak_kb"] / 1024.0)
            walls.append(r["wall"])
            lines.append(f"| {seed} | {r['sr']:.3f} | {r['med']} | {r['protos']} | "
                         f"{r['l1_cells']} | {r['l2_nodes']}/{r['l2_edges']} | "
                         f"{r['peak_kb']/1024.0:.1f} | {r['wall']:.1f} |")
            print(f"[{env_name} seed={seed}] sr={r['sr']:.3f} med={r['med']} "
                  f"L1={r['l1_cells']} L2={r['l2_nodes']}/{r['l2_edges']} "
                  f"RAM={r['peak_kb']/1024.0:.1f}MB wall={r['wall']:.1f}", flush=True)
        ts = torch.tensor(sr_list, dtype=torch.float32)
        tm = torch.tensor(med_list, dtype=torch.float32)
        tl = torch.tensor(l1_list, dtype=torch.float32)
        lines.append(f"| **mean±std** | {ts.mean():.3f}±{ts.std():.3f} | {tm.mean():.0f} | "
                     f"— | {tl.mean():.0f} | {sum(l2n_list)/len(l2n_list):.0f}/{sum(l2e_list)/len(l2e_list):.0f} | "
                     f"{sum(ram_list)/len(ram_list):.1f} | {sum(walls)/len(walls):.1f} |")
        lines.append("")
    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
