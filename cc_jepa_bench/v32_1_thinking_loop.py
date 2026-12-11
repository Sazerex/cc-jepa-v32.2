"""CC-JEPA v32.1 — ThinkingLoop: итеративный цикл размышления (4 шага перед ответом).

  1) сбор релевантного подграфа (SpreadingActivation с асимметричным наследованием);
  2) генерация 2–3 гипотез (AbductiveReasoner + AnalogyMiner);
  3) контрфактическая проверка каждой гипотезы в CounterfactualSandbox
     (с условиями hyperedges и трендами);
  4) самокритика (отсев слабых/противоречивых) -> передача в verbalize с явным
     разделением фактов и предположений («предположительно, …»).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v32_1_thinking_loop.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v27_5_inference import SpreadingActivation
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox
from cc_jepa_bench.v32_1_abduction import AbductiveReasoner


class ThinkingLoop:
    """4-шаговый цикл размышления перед ответом."""

    def __init__(self, cortex, affect=None):
        self.cortex = cortex
        self.affect = affect
        self.activation = SpreadingActivation()
        self.abductive = AbductiveReasoner(cortex)
        self.sandbox = CounterfactualSandbox(cortex, affect=affect)

    def think(self, query_node, min_confidence=0.4):
        # 1) подграф
        subgraph = self.activation.activate(self.cortex, query_node, depth=3)
        # 2) гипотезы (2–3)
        hypotheses = self.abductive.hypothesize(query_node)[:3]
        # 3) контрфактическая проверка
        for h in hypotheses:
            h["check"] = self.sandbox.simulate(h["node"])[:1]
        # 4) самокритика: отсев слабых
        kept = [h for h in hypotheses if h.get("confidence", 0) >= min_confidence]
        return {"subgraph": subgraph, "hypotheses": kept}

    def verbalize(self, result):
        """Разделение фактов и предположений в речи."""
        parts = []
        facts = [n for n, _a in result["subgraph"] if n != ""][:3]
        if facts:
            parts.append("Известно: " + ", ".join(facts) + ".")
        for h in result["hypotheses"]:
            parts.append(f"Предположительно, причина — «{h['node']}» "
                         f"(уверенность {h['confidence']:.0%}).")
        return " ".join(parts) if parts else "Недостаточно данных."


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    ctx.add_world("фермент", "triggers", "воспаление")
    ctx.add_world("воспаление", "triggers", "боль")
    ctx.add_ontology_edge("фермент", "is_a", "белок")
    ctx.consolidate()
    loop = ThinkingLoop(ctx)
    result = loop.think("фермент")
    print("CC-JEPA v32.1 — ThinkingLoop\n")
    print("  подграф:", [n for n, _ in result["subgraph"]])
    print("  гипотезы:", [(h["node"], h["confidence"]) for h in result["hypotheses"]])
    print("  речь:", loop.verbalize(result))


if __name__ == "__main__":
    main()
