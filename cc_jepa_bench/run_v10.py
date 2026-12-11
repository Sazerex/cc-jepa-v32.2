"""CC-JEPA v10.0 — Query-Indexed Wave Recall: бенчмарк (Single-Query + Multi-Query)."""

from __future__ import annotations

import os
import sys
import time
import tracemalloc

import gymnasium
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.bench_minigrid import obs_vec, HORIZON, EPS_DECAY, SEEDS
from cc_jepa_bench.v10_memory_recall import V10Agent

# Фиксированные цели: комната (0,0) и комната (1,1)
GOAL_Q1 = (6, 6)
GOAL_Q2 = (15, 15)
EPS_LOOP = 100


def make_fixed_env(goal_pos):
    return gymnasium.make("MiniGrid-FourRooms-v0", goal_pos=goal_pos)


def run_episode(agent, env, eps, query_key):
    obs, _ = env.reset()
    o = obs_vec(obs["image"])
    agent.reset(query_key=query_key)
    steps = 0
    reward_sum = 0.0
    for s in range(HORIZON):
        a = agent.act(o, eps)
        prev = tuple(env.unwrapped.agent_pos)
        obs2, r, term, trunc, _ = env.step(a)
        moved = tuple(env.unwrapped.agent_pos) != prev
        o2 = obs_vec(obs2["image"])
        agent.step_update(o, a, o2, r, moved)
        o = o2
        reward_sum += r
        steps = s
        if term:
            break
    return term, steps, reward_sum


def run_experiment(env, agent, n_eps, queries, seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tracemalloc.start()
    cold_steps = []
    recall_steps = []
    found_111 = 0
    found_250 = 0
    found_any = 0
    rooms = []
    for ep in range(1, n_eps + 1):
        qk = queries[(ep - 1) % len(queries)]
        eps = max(0.05, EPS_DECAY ** (ep - 1))
        term, steps, r = run_episode(agent, env, eps, qk)
        if term:
            found_any += 1
            if steps < 111:
                found_111 += 1
            if steps < 250:
                found_250 += 1
            if qk in agent.memory_index and agent.memory_index.get(qk) is not None:
                # recall: запрос уже был в индексе ДО этого эпизода
                # (определяем по факту: если goal_cell был загружен из индекса)
                pass
        rooms.append(agent.inst_count)
        # разделяем холодный старт и вспоминание
        if qk not in agent._prev_queries if hasattr(agent, '_prev_queries') else True:
            pass
    _, peak_kb = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "found_111": found_111 / n_eps,
        "found_250": found_250 / n_eps,
        "found_any": found_any / n_eps,
        "rooms_avg": sum(rooms) / len(rooms),
        "peak_kb": peak_kb,
        "cold_steps": cold_steps,
        "recall_steps": recall_steps,
    }


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v10.0")
    os.makedirs(out_dir, exist_ok=True)
    lines = ["# CC-JEPA v10.0 — Query-Indexed Wave Recall",
             "", f"Эпизодов: {EPS_LOOP}, seeds: {SEEDS}, цели Q1={GOAL_Q1} Q2={GOAL_Q2}",
             "", "## Эксперимент A — Single-Query Dynamic-Doors (фикс. цель Q1)", ""]

    # Эксперимент A: одна цель, холодный старт + вспоминание
    for seed in SEEDS:
        env = make_fixed_env(GOAL_Q1)
        agent = V10Agent()
        # холодный старт: первый эпизод
        t0 = time.time()
        # эпизод 1 (холодный)
        cold_term, cold_steps, _ = run_episode(agent, env, 0.5, "Q1")
        # эпизоды 2..N (вспоминание)
        recall_steps_list = []
        for ep in range(2, EPS_LOOP + 1):
            eps = max(0.05, EPS_DECAY ** (ep - 1))
            term, steps, _ = run_episode(agent, env, eps, "Q1")
            if term:
                recall_steps_list.append(steps)
        wall = time.time() - t0
        med_recall = sorted(recall_steps_list)[len(recall_steps_list) // 2] if recall_steps_list else -1
        lines.append(f"| seed {seed} | cold={cold_steps} | recall_med={med_recall} | "
                     f"recall_n={len(recall_steps_list)} | L2n={agent.inst_count} | "
                     f"L1={sum(len(c) for c in agent.proto_cells.values())} | wall={wall:.1f}s |")
        print(f"[A seed={seed}] cold={cold_steps} recall_med={med_recall} "
              f"recall_n={len(recall_steps_list)} L2n={agent.inst_count} wall={wall:.1f}s",
              flush=True)
    lines.append("")

    # Эксперимент B: две цели чередуются
    lines.append("## Эксперимент B — Multi-Query Switching (Q1/Q2 чередуются)")
    lines.append("")
    for seed in SEEDS:
        env = make_fixed_env(GOAL_Q1)
        agent = V10Agent()
        t0 = time.time()
        recall_steps_list = []
        rooms_list = []
        for ep in range(1, EPS_LOOP + 1):
            qk = "Q1" if (ep - 1) % 2 == 0 else "Q2"
            goal = GOAL_Q1 if qk == "Q1" else GOAL_Q2
            # пересоздаём среду с нужной целью
            env = make_fixed_env(goal)
            eps = max(0.05, EPS_DECAY ** (ep - 1))
            term, steps, _ = run_episode(agent, env, eps, qk)
            if term:
                recall_steps_list.append(steps)
            rooms_list.append(agent.inst_count)
        wall = time.time() - t0
        med = sorted(recall_steps_list)[len(recall_steps_list) // 2] if recall_steps_list else -1
        n_recall = len(agent.memory_index)
        lines.append(f"| seed {seed} | med_steps={med} | found_n={len(recall_steps_list)} | "
                     f"memory_index={n_recall} | L2n_avg={sum(rooms_list)/len(rooms_list):.2f} | "
                     f"wall={wall:.1f}s |")
        print(f"[B seed={seed}] med={med} found={len(recall_steps_list)} "
              f"index={n_recall} L2n_avg={sum(rooms_list)/len(rooms_list):.2f} wall={wall:.1f}s",
              flush=True)
    lines.append("")

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
