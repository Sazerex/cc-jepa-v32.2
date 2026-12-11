"""CC-JEPA v6.0 MHT — прогон на Empty-8x8 и FourRooms (5 seeds)."""

from __future__ import annotations

import os
import sys
import time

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
from cc_jepa_bench.v6_mht import V6Agent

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
    wall = time.perf_counter() - t0
    final_sr = sum(succ[-50:]) / 50 if succ else 0.0
    nodes = getattr(agent, "gn", -1)
    return {"reached": reached, "wall": wall, "sr": final_sr, "nodes": nodes}


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v6.0_dynamic")
    os.makedirs(out_dir, exist_ok=True)

    lines = ["# CC-JEPA v6.0 — Dynamic Topological SLAM",
             "",
             "Механизмы: раздельная островная/глобальная цель; инкрементальный мердж; "
             "MHT (взвешенные гипотезы + фальсификация по маске стен + активная "
             "дисамбигуация); якорь цели; Goal Invalidation on Visit; "
             "мягкий консенсус (Inlier Ratio >= 0.80); счётчики hits/misses; "
             "Spatial Overwrite при merge.",
             f"Железо: RTX 5070 Ti, PyTorch {torch.__version__}, seeds={SEEDS}",
             f"Горизонт/эпизоды: {MAX_EPISODES}", ""]

    for env_name in ENVS:
        lines.append(f"## {env_name}")
        lines.append("| seed | P1 ep->50% | SR (last 50) | global nodes | wall(s) |")
        lines.append("|---|---|---|---|---|")
        reached_list = []
        sr_list = []
        nodes_list = []
        walls = []
        for seed in SEEDS:
            env = make_env(env_name)
            agent = V6Agent()
            r = run_agent(agent, env, MAX_EPISODES, f"CC-JEPA-v6.0 {env_name}", seed=seed)
            reached = r["reached"] if r["reached"] is not None else MAX_EPISODES
            reached_list.append(reached)
            sr_list.append(r["sr"])
            nodes_list.append(r["nodes"])
            walls.append(r["wall"])
            lines.append(f"| {seed} | {reached} | {r['sr']:.3f} | {r['nodes']} | {r['wall']:.1f} |")
            print(f"[{env_name} seed={seed}] reached={reached} sr={r['sr']:.3f} "
                  f"nodes={r['nodes']} wall={r['wall']:.1f}", flush=True)
        t = torch.tensor(reached_list, dtype=torch.float32)
        ts = torch.tensor(sr_list, dtype=torch.float32)
        tn = torch.tensor(nodes_list, dtype=torch.float32)
        lines.append(f"| **mean±std** | {t.mean():.0f}±{t.std():.0f} | "
                     f"{ts.mean():.3f}±{ts.std():.3f} | {tn.mean():.0f}±{tn.std():.0f} | "
                     f"{sum(walls)/len(walls):.1f} |")
        lines.append("")

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
