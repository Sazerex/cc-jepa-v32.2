"""CC-JEPA v32.1 — абдуктивный вывод (поиск скрытых причин и недостающих звеньев).

При наблюдении следствия C ищем скрытые причины X через правила requires/triggers,
наследование по онтологии (is_a/part_of) и структурные аналогии (AnalogyMiner).
Гипотезы пишутся строго в cortex.hypotheses с modality="hypothesis" (не в факты).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v32_1_abduction.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class AbductiveReasoner:
    """Поиск скрытых причин: следствие C -> недостающая причина X (гипотеза)."""

    def __init__(self, cortex, analogy=None):
        self.cortex = cortex
        self.analogy = analogy

    def _has_node(self, node):
        return any(node in (x, y) for x, c, y in self.cortex.causal_edges)

    def _make(self, node, evidence, kind, confidence):
        h = {"node": node, "modality": "hypothesis", "confidence": confidence,
             "evidence": evidence, "kind": kind}
        self.cortex.hypotheses.append(h)
        return h

    def hypothesize(self, observed_C):
        """Найти скрытые причины/категории для следствия C (не в causal_edges)."""
        out = []
        # 1. любое ребро X -> C (requires/triggers/blocks); тип X по is_a/part_of — скрытая деталь
        for x, c, y in self.cortex.causal_edges:
            if y == observed_C:
                for tx, tc, ty in self.cortex.ontology_edges:
                    if tx == x and tc in ("is_a", "part_of") and not self._has_node(ty):
                        out.append(self._make(ty, [f"{x} {tc} {ty}"], "ontology", 0.5))
        # 2. категория самого C (is_a) — скрытая
        for x, c, y in self.cortex.ontology_edges:
            if x == observed_C and c == "is_a" and not self._has_node(y):
                out.append(self._make(y, [f"{observed_C} is_a {y}"], "ontology", 0.4))
        # 3. недостающая предпосылка X --requires--> C
        for x, c, y in self.cortex.causal_edges:
            if y == observed_C and c == "requires" and not self._has_node(x):
                out.append(self._make(x, [f"{x} requires {y}"], "rule", 0.6))
        # 4. аналогия (AnalogyMiner)
        if self.analogy is not None:
            for sig, domains in self.analogy.items():
                if len(domains) >= 2:
                    out.append(self._make(f"аналог::{domains[1]}",
                                          [f"мотив {sig}"], "analogy", 0.5))
                    break
        return out


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    # наблюдаемое следствие «воспаление», но причина «фермент» отсутствует в фактах
    ctx.add_world("фермент", "triggers", "воспаление")  # правило есть
    ctx.add_ontology_edge("воспаление", "is_a", "реакция")
    ctx.consolidate()
    # имитируем, что «фермент» не был извлечён как факт (скрытая причина)
    r = AbductiveReasoner(ctx)
    hyps = r.hypothesize("воспаление")
    print("CC-JEPA v32.1 — абдукция\n")
    for h in hyps:
        print(f"  гипотеза: {h['node']} (conf={h['confidence']}, kind={h['kind']}, "
              f"evidence={h['evidence']})")


if __name__ == "__main__":
    main()
