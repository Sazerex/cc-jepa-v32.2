"""Канонический зеркальный слайсинг: быстрая проверка (Empty-8x8 + FourRooms, 5 seeds).

Правила:
1) Канонический эталон — глобальная карта G фиксируется и не переориентируется.
2) Read-only belief mode при len(H) > 1: merge() запрещён, навигация по канонической
   гипотезе (min canonical key).
3) merge() — строго при len(H) == 1.
"""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.bench_minigrid import (
    MiniGridNotch,
    make_env,
    run_agent,
    SEEDS,
    MAX_EPISODES,
)

ENVS = ["MiniGrid-Empty-8x8-v0", "MiniGrid-FourRooms-v0"]


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v6.0_canonical")
    os.makedirs(out_dir, exist_ok=True)

    lines = ["# CC-JEPA v6.0 — Канонический зеркальный слайсинг (быстрая проверка)",
             "",
             "Правила: канонический эталон; read-only belief mode при len(H) > 1 "
             "(merge запрещён); merge строго при len(H) == 1.",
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
            agent = MiniGridNotch()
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
