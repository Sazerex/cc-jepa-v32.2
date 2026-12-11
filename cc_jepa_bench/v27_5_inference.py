"""CC-JEPA v27.5 — активный вывод (Фристон/JEPA) + распространяющаяся активация (ACT-R).

ActiveInference: когда граф чувствует «сюрприз»/неполноту (gap), система сама
формулирует целевой уточняющий вопрос или эксперимент — замыкается цикл
«мозг → вопрос → сличение» (Анохин).

SpreadingActivation: затухающая активация по ассоциативным связям графа — при
запросе всплывают не только прямые совпадения, но и релевантные ассоциации из
прошлого опыта.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_5_inference.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class ActiveInference:
    """Генерация уточняющих вопросов по пробелам графа (0-LLM, grounding)."""

    @staticmethod
    def _is_actor(cortex, node):
        """Субъект действия (актор) = источник triggers-рёбер (сам инициирует действия)."""
        return any(x == node and c == "triggers" for x, c, y in cortex.causal_edges)

    @staticmethod
    def _is_pronoun(word):
        """Относительные/вопросительные местоимения — не акторы."""
        if word in ("что", "который", "которая", "которое", "которые", "кто", "это",
                    "он", "она", "оно", "они", "его", "её", "их", "то", "те"):
            return True
        try:
            import pymorphy3
            return str(pymorphy3.MorphAnalyzer().parse(word)[0].tag.POS) in ("PRON", "CONJ")
        except Exception:
            return False

    @staticmethod
    def _nominative(word):
        """Именительный падеж через pymorphy3 (fallback — исходное слово)."""
        try:
            import pymorphy3
            p = pymorphy3.MorphAnalyzer().parse(word)[0]
            return p.inflect({"nomn"}).word if p.inflect({"nomn"}) else word
        except Exception:
            return word

    def questions(self, cortex, topk=3):
        qs = []
        lam = getattr(cortex, "lambda_field", {})
        indeg = Counter(y for x, c, y in cortex.causal_edges)

        # 1. узлы с высоким λ и без входящих причин (необъяснённые)
        for node, l in sorted(lam.items(), key=lambda kv: -kv[1]):
            if l > 0.5 and indeg.get(node, 0) == 0:
                if self._is_pronoun(node):
                    continue
                if self._is_actor(cortex, node):
                    qs.append(f"Какова роль «{self._nominative(node)}»? (субъект действия)")
                else:
                    qs.append(f"Что привело к «{self._nominative(node)}»? "
                              f"(риск λ={l:.1f}, причина не найдена)")

        # 2. слепые зоны ToM (критическая связь вне веры)
        tom = getattr(cortex, "tom", None)
        if tom is not None:
            for agent in tom.agents():
                _d, b = tom.divergence(agent)
                for x, c, y, _crit in b[:1]:
                    qs.append(f"Почему «{agent.rsplit('@', 1)[0]}» не заметил "
                              f"связь {x} → {y}?")

        # 3. недостающие базовые ресурсы
        from cc_jepa_bench.v23_2_wave import base_resources
        base = base_resources(cortex.causal_edges)
        if base:
            qs.append(f"Откуда взять: {', '.join(sorted(base)[:3])}?")

        return qs[:topk]


class SpreadingActivation:
    """Затухающая активация по графу (ACT-R): ассоциативный recall."""

    def activate(self, cortex, query_node, depth=3, decay=0.5):
        # fwd: node -> [(channel, target, weight)]
        fwd = defaultdict(list)
        for x, c, y in cortex.causal_edges:
            fwd[x].append((c, y, 1.0))
        # онтология: асимметричное наследование — вверх по таксономии (частное->общее)
        # сильнее (0.85), вниз (общее->частное) слабее (0.35), чтобы поле не раздувалось
        for x, c, y in getattr(cortex, "ontology_edges", []):
            if c == "is_a":
                fwd[x].append((c, y, 0.85))  # child -> parent
                fwd[y].append((c, x, 0.35))  # parent -> child
            elif c == "part_of":
                fwd[x].append((c, y, 0.6))
                fwd[y].append((c, x, 0.4))
            else:
                fwd[x].append((c, y, 0.5))
        act = {query_node: 1.0}
        frontier = [query_node]
        for _ in range(depth):
            nxt = []
            for n in frontier:
                for _c, m, w in fwd.get(n, []):
                    act[m] = act.get(m, 0.0) + act.get(n, 0.0) * decay * w
                    nxt.append(m)
            frontier = nxt
        ranked = sorted(((k, round(v, 3)) for k, v in act.items() if k != query_node),
                        key=lambda kv: -kv[1])
        return ranked


def main():
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "вода"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод")]:
        ctx.add_world(x, c, y)
    ctx.consolidate()
    print("=== Active Inference (вопросы по пробелам) ===")
    for q in ActiveInference().questions(ctx):
        print(f"  {q}")
    print("\n=== Spreading Activation (запрос «выживание») ===")
    for node, act in SpreadingActivation().activate(ctx, "выживание"):
        print(f"  {node}: {act}")


if __name__ == "__main__":
    main()
