"""CC-JEPA v27.6 — консолидация памяти («сон» / сжатие эпизодов, 0-LLM).

При росте графа до десятков тысяч узлов малозначимые проходные детали должны
затухать, а повторяющиеся паттерны, прецеденты ошибок (Шенк) и эмоционально
заряженные узлы (Дамасио) — закрепляться в долговременной семантической памяти.

Significance узла = Causal Centrality + λ-риск + |valence|:
  * проходная деталь (низкая centrality + низкий λ + нейтральная валентность) -> затухает;
  * повторяющийся паттерн / прецедент / эмоционально заряженный узел -> закрепляется.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_6_consolidation.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class ConsolidationEngine:
    """Сжатие эпизодической памяти: значимые закрепляются, шум затухает."""

    def __init__(self, keep_frac=0.6):
        self.keep_frac = keep_frac

    def significance(self, cortex, affect=None):
        """Значимость = centrality + λ + |valence| + наследование по requires
        + бонус базового ресурса (вода не затухает, если нужна для выживания)."""
        edges = cortex.causal_edges
        nodes = self._nodes(cortex)
        base = {}
        for node in nodes:
            cent = cortex.centrality.get(node, 0.0)
            lam = cortex.lambda_field.get(node, 0.0)
            val = affect.valence_of("", node) if affect else 0.0
            is_precedent = any(p.get("x") == node or p.get("y") == node
                               for p in cortex.precedents)
            base[node] = cent + lam + abs(val) + (0.5 if is_precedent else 0.0)

        # структурное наследование: B (требуемое) наследует долю A (требующего)
        sig = dict(base)
        for _ in range(3):
            for x, c, y in edges:
                if c == "requires":
                    sig[y] = sig.get(y, 0.0) + sig.get(x, 0.0) * 0.5

        # бонус за статус базового ресурса (неоткуда взять — критично)
        from cc_jepa_bench.v23_2_wave import base_resources
        for b in base_resources(edges):
            sig[b] = sig.get(b, 0.0) + 1.0

        # таксономические корни (is_a/part_of) не затухают при консолидации
        for x, c, y in getattr(cortex, "ontology_edges", []):
            if c in ("is_a", "part_of"):
                sig[x] = sig.get(x, 0.0) + 0.8
                sig[y] = sig.get(y, 0.0) + 0.8

        return sig

    @staticmethod
    def _nodes(cortex):
        return {n for e in cortex.causal_edges for n in (e[0], e[2])}

    def consolidate(self, cortex, affect=None):
        """Возвращает (kept, faded): значимые узлы и затухающие малозначимые."""
        sig = self.significance(cortex, affect)
        if not sig:
            return [], []
        ordered = sorted(sig.values())
        k = max(1, int(len(ordered) * self.keep_frac))
        threshold = ordered[-k] if k <= len(ordered) else 0.0
        kept = sorted((n for n, s in sig.items() if s >= threshold and s > 0),
                      key=lambda n: -sig[n])
        faded = sorted((n for n, s in sig.items() if s < threshold or s == 0),
                       key=lambda n: sig[n])
        return kept, faded


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
    ctx = CognitiveCortex()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "вода"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод"),
                    ("прохожий", "triggers", "камень")]:  # проходная деталь
        ctx.add_world(x, c, y)
    ctx.consolidate()
    affect = AssociativeAffectEngine()
    affect.register_experience("успех", "огонь", "согрел")  # эмоц. заряд
    eng = ConsolidationEngine(keep_frac=0.6)
    kept, faded = eng.consolidate(ctx, affect)
    print("CC-JEPA v27.6 — консолидация памяти\n")
    print(f"  закреплено (значимые): {kept}")
    print(f"  затухает (шум):        {faded}")


if __name__ == "__main__":
    main()
