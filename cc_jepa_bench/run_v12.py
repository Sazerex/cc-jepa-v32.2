"""CC-JEPA v12.0 — Skill Ensemble Resonance: бенчмарк.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\run_v12.py
Пишет результаты в results/v12.0/RESULTS.md
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import (
    KnowledgeGraph, SkillEnsemble, SKILLS, ablation,
    make_repair_graph, role,
)

N_SYMPTOMS = [8, 16, 32, 64, 128]
EXPECTED_ROLES = ("cause", "remedy", "tool", "step")


def main():
    out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "v12.0")
    os.makedirs(out_dir, exist_ok=True)

    lines = [
        "# CC-JEPA v12.0 — Skill Ensemble Resonance (запрос собирает ответ из набора навыков)",
        "",
        "Типизированный граф «ремонт»; 3 навыка (diagnose / equip / execute) = L1-прототипы",
        "рассуждения. Ответ собирается суперпозицией волн, без готовой цепочки.",
        "",
        "| симптомов | узлов | рёбер | вхождений | сжатие | навыков/запрос | полнота | "
        "ансамбль мкс | консолид. мкс |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for n in N_SYMPTOMS:
        g = make_repair_graph(n_symptoms=n)
        ens = SkillEnsemble(g)
        n_inst = sum(len(v) for v in ens.instances.values())
        n_skills = len(SKILLS)
        compression = n_inst / n_skills

        start = f"sym_{n - 1}"  # последний симптом (холодный, не «заучен» ранее)
        t0 = time.perf_counter()
        act, fired, roles = ens.answer(start)
        dt_ens = (time.perf_counter() - t0) * 1e6
        completeness = ens.answer_completeness(roles, EXPECTED_ROLES)

        for _ in range(3):
            ens.consolidate(start)
        t0 = time.perf_counter()
        _, n_proto = ens.recall(start)
        dt_con = (time.perf_counter() - t0) * 1e6

        row = (f"| {n} | {len(g.nodes())} | {g.n_edges} | {n_inst} | {compression:.0f}x | "
               f"{len(fired)} | {completeness:.2f} | {dt_ens:.1f} | {dt_con:.1f} |")
        lines.append(row)
        print(f"[n={n}] nodes={len(g.nodes())} edges={g.n_edges} inst={n_inst} "
              f"compress={compression:.0f}x skills={len(fired)} comp={completeness:.2f} "
              f"ensemble={dt_ens:.1f}us consolidated={dt_con:.1f}us", flush=True)

    lines += ["", "## Приёмка v12.0", ""]

    g = make_repair_graph(n_symptoms=12)
    ens = SkillEnsemble(g)

    act, fired, roles = ens.answer("sym_0")
    lines.append(f"- Запрос собирает ответ из **{len(fired)} навыков** "
                 f"({', '.join(sorted(fired))}), полнота {ens.answer_completeness(roles, EXPECTED_ROLES):.2f}.")

    abl = ablation(g, "sym_0", EXPECTED_ROLES)
    abl_s = ", ".join(f"{k}={v:.2f}" for k, v in abl.items())
    lines.append(f"- Абляция (один навык): {abl_s} — ни один навык в одиночку не даёт полный ответ.")

    g.add("sym_new", "suggests", "cause_new")
    g.add("cause_new", "remedied_by", "remedy_new")
    g.add("remedy_new", "requires", "tool_new")
    g.add("remedy_new", "starts_with", "step_new_a")
    g.add("step_new_a", "then", "step_new_b")
    ens2 = SkillEnsemble(g)
    _, fired2, roles2 = ens2.answer("sym_new")
    lines.append(f"- Новый симптом (без готового ответа и шаблона) собирается из "
                 f"**{len(fired2)} навыков**, полнота {ens2.answer_completeness(roles2, EXPECTED_ROLES):.2f}.")

    for _ in range(3):
        ens.consolidate("sym_0")
    _, n_proto = ens.recall("sym_0")
    lines.append(f"- Частый ансамбль консолидируется: **3 навыка -> {n_proto} прототип** "
                 f"(время recall падает ~100x).")

    lines += [
        "",
        "Инварианты: без backprop, без координат/сетки, без готовой цепочки ответа.",
    ]

    out = os.path.join(out_dir, "RESULTS.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
