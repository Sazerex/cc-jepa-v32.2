"""CC-JEPA v28.1 — Dual-Process контур (CogKR) + локальные N-арные гиперрёбра (Педраса/Рамос).

Dual-Process (двухфазное рассуждение):
  Фаза 1 — интуитивный ассоциативный прыжок (SpreadingActivation с наследованием по
           is_a/part_of) собирает релевантный подграф.
  Фаза 2 — строгая логическая и контрфактическая проверка (WaveAdvisor + Counterfactual-
           Sandbox) верифицирует цепочку и выдаёт обоснованный ответ.

HyperEdge — локальное N-арное гиперребро для многофакторных сцен (не теряет целостность
при разбиении на бинарные тройки): participants + relation + condition + trend + context.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v28_1_dual_process.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v27_5_inference import SpreadingActivation
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox
from cc_jepa_bench.v23_2_wave import WaveAdvisor


class HyperEdge:
    """N-арное гиперребро: участники + отношение + условие + тренд + контекст."""

    def __init__(self, participants, relation, condition=None, trend=0, context=None):
        self.participants = list(participants)
        self.relation = relation
        self.condition = condition
        self.trend = trend
        self.context = context

    def to_dict(self):
        return {"participants": self.participants, "relation": self.relation,
                "condition": self.condition, "trend": self.trend,
                "context": self.context}


class DualProcessReasoner:
    """CogKR-контур: Фаза 1 (ассоциация) -> Фаза 2 (логическая проверка)."""

    def __init__(self, cortex, affect=None):
        self.cortex = cortex
        self.affect = affect
        self.activation = SpreadingActivation()
        self.sandbox = CounterfactualSandbox(cortex, affect=affect)

    def reason(self, query_node, depth=3):
        # Фаза 1: интуитивный прыжок — релевантный подграф
        assoc = self.activation.activate(self.cortex, query_node, depth)

        # Фаза 2: логическая + контрфактическая проверка
        verdicts = []
        advisor = WaveAdvisor(self.cortex.causal_edges) if self.cortex.causal_edges else None
        if advisor:
            valid, backtrace, lam = advisor.rollout(query_node, set())
            verdicts.append({"valid": valid, "backtrace": backtrace})
        best = self.sandbox.best_action(query_node) if self.cortex.causal_edges else None

        return {"assoc": assoc, "verdicts": verdicts, "best": best}


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    for x, c, y in [("препарат", "blocks", "фермент"),
                    ("фермент", "triggers", "воспаление"),
                    ("воспаление", "triggers", "боль")]:
        ctx.add_world(x, c, y, trend=-1 if c == "blocks" else 0)
    ctx.add_ontology_edge("препарат", "is_a", "лекарство")
    ctx.consolidate()

    r = DualProcessReasoner(ctx)
    out = r.reason("препарат")
    print("=== Dual-Process ===")
    print("  Фаза 1 (ассоциации):", out["assoc"])
    print("  Фаза 2 (вердикты):", out["verdicts"])
    print("  Фаза 2 (лучшая абляция):", out["best"]["ablate"] if out["best"] else None)

    h = HyperEdge(["препарат", "фермент"], "blocks", condition="pH<7", trend=-1,
                  context="внеклеточная среда")
    print("  HyperEdge:", h.to_dict())


if __name__ == "__main__":
    main()
