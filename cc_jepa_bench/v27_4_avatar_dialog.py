"""CC-JEPA v27.4 — диалог «Аватара»: глубина (L1-L4) + тон (нейромодуляторы) + прецеденты.

Соединяет «мозг» (MultiLevelReasoner, AssociativeAffectEngine, CounterfactualSandbox,
прецеденты сбоев ожиданий) с «голосом» (verbalize). 0-LLM, CPU.

Глубина управляется вопросом:
  «что случилось?» -> L1 (факты);  «почему/зачем/как?» -> L2 (механизм);
  «мораль/вывод/закономерность?» -> L3 (паттерны+инварианты);
  «просчёт/ошибка/что если?» -> L4 (belief vs world + гипотезы + песочница).
Тон управляется нейромодуляторами: risk_alert -> собранный/предупреждающий,
trust_bond -> тёплый/поддерживающий.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_4_avatar_dialog.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v27_1_reasoner import MultiLevelReasoner
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox


def _tone_prefix(tone):
    if tone == "cautious":
        return ("Обрати внимание на риски: ", "Важно проверить, ")
    if tone == "warm":
        return ("Похоже, здесь есть нюанс: ", "Давай разберём спокойно: ")
    return ("", "")


def answer_avatar(cortex, brain, query, affect=None, offline=True):
    reasoner = MultiLevelReasoner(cortex)
    q = query.strip().lower()
    tone = affect.tone() if affect else "neutral"
    prefix, prefix2 = _tone_prefix(tone)

    # --- L2: механизм («почему/зачем/как») ---
    if any(k in q for k in ("почему", "зачем", "как работ", "механизм", "из-за чего", "как устро")):
        chains = reasoner.level2_full()
        if not chains:
            return "В прочитанном материале нет явной причинно-следственной цепочки."
        parts = []
        for ch in chains[:5]:
            if ch["type"] == "protective":
                parts.append(f"{prefix}{ch['cause']} создаёт проблему «{ch['problem']}», "
                             f"но «{ch['action']}» порождает «{ch['resource']}», который "
                             f"блокирует «{ch['cause']}» — и проблема снимается.")
            else:  # process — дискурсивная сборка по surface_span + связкам
                edges = ch.get("edges", [])
                if not edges:
                    parts.append(f"{prefix}Процесс: {' → '.join(ch['path'])}.")
                    continue
                from cc_jepa_bench.verbalize import _render_edge
                rendered = []
                for x, c, y in edges:
                    surf = getattr(cortex, "surfaces", {}).get((x, c, y))
                    s = _render_edge(x, c, y, surf, lang="ru")
                    q = getattr(cortex, "qualifiers", {}).get((x, c, y))
                    if q and q.get("condition"):
                        s += f" при {q['condition']}"
                    rendered.append(s)
                parts.append(f"{prefix}{', '.join(rendered)}.")
        return " ".join(parts)

    # --- L3: закономерность/вывод ---
    if any(k in q for k in ("мораль", "вывод", "закономер", "закон", "паттерн", "принцип")):
        meta = reasoner.level3()
        if not meta:
            return "Явных повторяющихся закономерностей пока не накоплено."
        items = ", ".join(f"«{x}» (повторяется {n} раз)" for (x, c), n in meta)
        return f"{prefix}Наблюдается повторяющаяся закономерность: {items}."

    # --- L4: просчёт / что если ---
    if any(k in q for k in ("просчёт", "ошибк", "что если", "что будет", "убрать",
                            "альтернатив", "не учёл", "что произойдёт")):
        l4 = reasoner.level4()
        parts = []
        if l4["hypotheses"]:
            parts.append(f"{prefix}Просчёт: {l4['hypotheses'][0]}. ")
        if cortex.causal_edges:
            sandbox = CounterfactualSandbox(cortex, affect=affect)
            goal = cortex.causal_edges[0][0]
            best = sandbox.best_action(goal)
            if best:
                node = best["ablate"]
                try:
                    import pymorphy3
                    p = pymorphy3.MorphAnalyzer().parse(node)[0]
                    node = p.inflect({"nomn"}).word if p.inflect({"nomn"}) else node
                except Exception:
                    pass
                parts.append(f"{prefix2}лучший вариант действий — не трогать "
                             f"«{node}» (score {best['score']}).")
        return " ".join(parts) if parts else "Явных просчётов не выявлено."

    # --- L1: факты (базовый verbalize) ---
    from cc_jepa_bench.v23_3_integration import answer_v23
    return answer_v23(brain, cortex.summary(), query, offline=offline)


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    from cc_jepa_bench.curriculum_feeder import Brain
    from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
    ctx = CognitiveCortex()
    brain = Brain()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод")]:
        ctx.add_world(x, c, y)
        brain.add(x, c, y)
    ctx.consolidate()
    ctx.index_precedents()
    affect = AssociativeAffectEngine()
    affect.register_experience("провал", "огонь", "разрушил")  # кортизол
    for q in ["что случилось?", "почему добыли огонь?", "в чём закономерность?",
              "в чём просчёт?"]:
        print(f"Q: {q}\nA: {answer_avatar(ctx, brain, q, affect)}\n")


if __name__ == "__main__":
    main()
