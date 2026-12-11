"""v4.0 (Notches) — 5-seed приёмочный прогон: 2D/3D, node count, min_pairwise_dist, P1/P2."""

from __future__ import annotations

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.core_cc_jepa import CCJEPAAgentV2
from cc_jepa_bench.env_gridworld import GridWorld

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 102, 202, 302, 402]
D = 96
SUCCESS_WINDOW = 50
TARGET = 0.85
MAX_EPISODES = 400
EPS_DECAY = 0.99


def make_env(seed, sd):
    return GridWorld(size=8 if sd == 2 else 6, seed=seed, device=DEV, spatial_dims=sd)


def run_phase(agent, env, max_ep):
    succ = []
    reached = None
    t0 = time.perf_counter()
    for ep in range(1, max_ep + 1):
        eps = max(0.05, EPS_DECAY ** (ep - 1))
        pos = env.reset(1)
        goal = env.sample_goal(pos.reshape(1, env.dims), 1)
        agent.reset()
        done = False
        for _ in range(env.horizon):
            a = agent.act(pos, goal, eps)
            npos, r, done = env.step(pos, goal, a)
            agent.step_update(pos, goal, a, npos, r, done)
            pos = npos
            if done:
                break
        agent.episode_end()
        succ.append(1.0 if done else 0.0)
        if reached is None and len(succ) >= SUCCESS_WINDOW:
            if sum(succ[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW >= TARGET:
                reached = ep
    if DEV == "cuda":
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    final_sr = sum(succ[-SUCCESS_WINDOW:]) / SUCCESS_WINDOW if succ else 0.0
    return {"reached": reached, "wall": wall, "sr": final_sr}


def main():
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v4.0"), exist_ok=True)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v4.0", "RESULTS.md")
    lines = ["# CC-JEPA-v4.0 (Notches) — приёмочный прогон, 5 seeds",
             f"- Железо: RTX 5070 Ti, PyTorch {torch.__version__}", "",
             "| Среда | P1_ep | P2_ep | nodes | min_dist |", "|---|---|---|---|---|"]
    for sd in [2, 3]:
        p1s, p2s, nss, mds = [], [], [], []
        for seed in SEEDS:
            env = make_env(seed, sd)
            ag = CCJEPAAgentV2(env, d=D, seed=seed, train_interval=8, device=DEV)
            p1 = run_phase(ag, env, MAX_EPISODES)
            env.shift_rules("invert")
            ag.on_shift()
            p2 = run_phase(ag, env, MAX_EPISODES)
            p1s.append(p1["reached"] if p1["reached"] is not None else MAX_EPISODES)
            p2s.append(p2["reached"] if p2["reached"] is not None else MAX_EPISODES)
            nss.append(ag.graph.n_nodes)
            mds.append(ag.graph.min_pairwise_dist())
            print(f"[{sd}D seed={seed}] P1={p1s[-1]} P2={p2s[-1]} nodes={nss[-1]} "
                  f"min_dist={mds[-1]:.3f}", flush=True)
        p1t = torch.tensor(p1s, dtype=torch.float32)
        p2t = torch.tensor(p2s, dtype=torch.float32)
        nst = torch.tensor(nss, dtype=torch.float32)
        mdt = torch.tensor(mds, dtype=torch.float32)
        lines.append(f"| {sd}D | {p1t.mean():.0f}±{p1t.std():.0f} | {p2t.mean():.0f}±{p2t.std():.0f} | "
                     f"{nst.mean():.0f} | {mdt.mean():.2f} |")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nОтчёт: {out}")


if __name__ == "__main__":
    main()
