"""CC-JEPA v7.1 — Compositional Memory: 5-seed прогон (Empty-8x8 + FourRooms)."""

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
from cc_jepa_bench.v7_compositional import V7Agent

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
    _, peak_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    wall = time.perf_counter() - t0
    final_sr = sum(succ[-50:]) / 50 if succ else 0.0
    return {
        "reached": reached,
        "wall": wall,
        "sr": final_sr,
        "metric_nodes": getattr(agent, "gn", -1),
        "protos": len(agent.protos),
        "l1_cells": agent._l1_nodes(),
        "instances": agent.inst_count,
        "portals": len(agent.portal_edges),
        "peak_kb": peak_kb,
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v7.1")
    os.makedirs(out_dir, exist_ok=True)

    lines = ["# CC-JEPA v7.1 — Compositional Memory + Corner Hashing",
             "",
             "Двухуровневая факторизованная память поверх навигации v6.0: "
             "библиотека переиспользуемых модулей-прототипов (Уровень 1, "
             "канонический зеркальный слайсинг) + эфемерный граф порталов "
             "(Уровень 2). Corner/Anchor Hashing ускоряет overlap-матчинг с "
             "O(4·|M|²·|P|) до O(4·|P|·|M|).",
             f"Железо: RTX 5070 Ti, PyTorch {torch.__version__}, seeds={SEEDS}",
             f"Горизонт/эпизоды: {MAX_EPISODES}", ""]

    for env_name in ENVS:
        lines.append(f"## {env_name}")
        lines.append("| seed | P1 ep->50% | SR (last 50) | metric nodes | L1 cells | L2 protos | RAM(MB) | wall(s) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        sr_list, metric_list, l1_list, proto_list, walls, rams = [], [], [], [], [], []
        for seed in SEEDS:
            env = make_env(env_name)
            agent = V7Agent()
            r = run_agent(agent, env, MAX_EPISODES, f"CC-JEPA-v7.1 {env_name}", seed=seed)
            reached = r["reached"] if r["reached"] is not None else MAX_EPISODES
            sr_list.append(r["sr"])
            metric_list.append(r["metric_nodes"])
            l1_list.append(r["l1_cells"])
            proto_list.append(r["protos"])
            walls.append(r["wall"])
            rams.append(r["peak_kb"] / 1024.0)
            lines.append(f"| {seed} | {reached} | {r['sr']:.3f} | {r['metric_nodes']} "
                         f"| {r['l1_cells']} | {r['protos']} | {r['peak_kb']/1024.0:.2f} | {r['wall']:.1f} |")
            print(f"[{env_name} seed={seed}] reached={reached} sr={r['sr']:.3f} "
                  f"metric={r['metric_nodes']} L1={r['l1_cells']} protos={r['protos']} "
                  f"RAM={r['peak_kb']/1024.0:.1f}MB wall={r['wall']:.1f}", flush=True)
        ts = torch.tensor(sr_list, dtype=torch.float32)
        tm = torch.tensor(metric_list, dtype=torch.float32)
        tl = torch.tensor(l1_list, dtype=torch.float32)
        tp = torch.tensor(proto_list, dtype=torch.float32)
        tr = torch.tensor(rams, dtype=torch.float32)
        lines.append(f"| **mean±std** | — | {ts.mean():.3f}±{ts.std():.3f} | "
                     f"{tm.mean():.0f}±{tm.std():.0f} | {tl.mean():.0f}±{tl.std():.0f} | "
                     f"{tp.mean():.0f}±{tp.std():.0f} | {tr.mean():.2f} | {sum(walls)/len(walls):.1f} |")
        lines.append("")

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()

