"""CC-JEPA v27.3 — контрфактическая песочница + поиск инвариантов (0-LLM).

CounterfactualSandbox: симуляция «что если» поверх графа — системное отключение/
изменение узлов (ablation), прогон волны λ по всем веткам, выбор оптимальной
траектории (максимум valence при минимуме λ).

InvariantMiner: поиск топологически одинаковых каузальных правил, повторяющихся
в разных эпизодах без исключений -> фиксация как открытых закономерностей.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_3_sandbox.py
"""

from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_2_wave import lambda_backpropagate, causal_centrality_edges
from cc_jepa_bench.v27_2_affect import outcome_valence

_MORPH = None


def _morph_analyzer():
    """Ленивый синглтон pymorphy3 (MorphAnalyzer дорог: ~100 мс на создание)."""
    global _MORPH
    if _MORPH is None:
        import pymorphy3
        _MORPH = pymorphy3.MorphAnalyzer()
    return _MORPH


class CounterfactualSandbox:
    """«Что если»: абляция узлов + волна последствий + выбор лучшей траектории.

    Соматические маркеры (Дамасио): ветки с отрицательной валентностью отсекаются
    до прогона волны (affect.prune).
    """

    def __init__(self, cortex, gamma=0.7, affect=None):
        self.cortex = cortex
        self.gamma = gamma
        self.affect = affect

    def _edges_without(self, node):
        return [e for e in self.cortex.causal_edges if node not in (e[0], e[2])]

    def simulate(self, goal, context=None, hyperedges=None):
        """Для каждой абляции узла: волна λ от цели; score = valence - λ.

        Учёт гиперрёбер (v32.0): узел-участник гиперребра с НЕвыполненным условием
        помечается неактивным (не влияет на волну); trend ±1 взвешивает вклад ребра.
        """
        hyperedges = hyperedges if hyperedges is not None \
            else getattr(self.cortex, "hyperedges", [])
        inactive = set()
        for h in hyperedges:
            if h.get("condition") and not self._condition_met(h["condition"], context):
                inactive.update(h["participants"])
        results = []
        nodes = {n for e in self.cortex.causal_edges for n in (e[0], e[2])}
        for node in nodes:
            if node == goal or self._is_adjective(node):
                continue
            if node in inactive:
                results.append({"ablate": node, "risk": float("inf"),
                                "valence": 0.0, "score": float("-inf"),
                                "pruned": True, "inactive": True})
                continue
            val = 0.0
            if self.affect is not None:
                val = self.affect.valence_of(context or "", node)
                if val < 0:
                    results.append({"ablate": node, "risk": float("inf"),
                                    "valence": val, "score": float("-inf"),
                                    "pruned": True, "inactive": False})
                    continue
            edges = self._edges_without(node)
            lam = lambda_backpropagate(edges, {goal: 1.0}, self.gamma,
                                       trends=self._trends())
            risk = max(lam.values()) if lam else 0.0
            score = val - risk
            results.append({"ablate": node, "risk": round(risk, 2),
                            "valence": val, "score": round(score, 2),
                            "pruned": False, "inactive": False})
        results.sort(key=lambda r: -r["score"])
        return results

    def _trends(self):
        return {e: q.get("trend", 0) for e, q in getattr(self.cortex, "qualifiers", {}).items()}

    @staticmethod
    def _condition_met(condition, context):
        if not condition:
            return True
        if context is None:
            return False  # без контекста условие не подтверждено
        return any(k in str(context).lower() for k in str(condition).lower().split())

    @staticmethod
    def _is_adjective(word):
        """Одиночное прилагательное (ADJF/PRTF) — не кандидат на абляцию."""
        try:
            return str(_morph_analyzer().parse(word)[0].tag.POS) in ("ADJF", "PRTF")
        except Exception:
            return False

    def best_action(self, goal, context=None):
        res = self.simulate(goal, context)
        return res[0] if res else None


class InvariantMiner:
    """Топологически одинаковые каузальные правила без исключений."""

    def mine(self, episodes):
        """episodes: список графов (списки рёбер (x, c, y)). Ищет повторяющиеся
        (канал, степень-входа/выхода) паттерны-правила без контрпримера."""
        rules = Counter()
        for edges in episodes:
            seen = set()
            for x, c, y in edges:
                sig = (c, self._deg(edges, x, "out"), self._deg(edges, y, "in"))
                if sig not in seen:
                    rules[sig] += 1
                    seen.add(sig)
        total = len(episodes)
        invariants = [(sig, cnt) for sig, cnt in rules.items() if cnt == total]
        return invariants

    @staticmethod
    def _deg(edges, node, direction):
        if direction == "out":
            return sum(1 for x, _c, _y in edges if x == node)
        return sum(1 for _x, _c, y in edges if y == node)


class MotifMiner:
    """Содержательные L3-мотивы: последовательности семантических классов действий.

    Имена сущностей заменяются на класс действия (deception/creation/destruction/
    avoidance/requires), затем ищутся повторяющиеся подпоследовательности длиной
    2–4 шага, встречающиеся в разных сказках (сквозные сюжетные мотивы).
    """

    @staticmethod
    def action_class(channel, verb, boot=None, trend=0):
        if channel == "communication":
            return "deception"
        if channel == "blocks":
            return "avoidance"
        if channel == "requires":
            return "requires"
        cls = boot.verb_classes.get(verb) if boot else None
        if cls == "destruction":
            return "destruction"
        if cls == "creation":
            return "creation"
        # типизация нейтрального action через качественный тренд (QPT)
        if trend < 0:
            return "decrease"
        if trend > 0:
            return "increase"
        return "action"

    def mine(self, tale_sequences, min_len=2, max_len=4):
        """tale_sequences: список списков классов действий. Возвращает (мотив, сказок).

        L3-Compression: подряд идущие нейтральные шаги action -> action схлопываются
        в единый action+ (Run-Length Encoding), чтобы в мотиве оставались только
        значимые узлы смены состояния.
        """
        motifs = defaultdict(set)
        for tale_id, seq in enumerate(tale_sequences):
            comp = self._rle(seq)
            n = len(comp)
            for L in range(min_len, max_len + 1):
                for i in range(n - L + 1):
                    motifs[tuple(comp[i:i + L])].add(tale_id)
        result = [(m, len(t)) for m, t in motifs.items() if len(t) >= 2]
        result.sort(key=lambda x: (-len(x[0]), -x[1]))
        return result

    @staticmethod
    def _rle(seq):
        """Run-Length Encoding: серия нейтральных action -> action+."""
        out = []
        run = 0
        for s in seq:
            if s == "action":
                run += 1
            else:
                if run == 1:
                    out.append("action")
                elif run > 1:
                    out.append("action+")
                run = 0
                out.append(s)
        if run == 1:
            out.append("action")
        elif run > 1:
            out.append("action+")
        return out


def main():
    print("CC-JEPA v27.3 — песочница + инварианты\n")
    from cc_jepa_bench.v23_3_integration import CognitiveCortex
    ctx = CognitiveCortex()
    for x, c, y in [("выживание", "requires", "вода"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "укрытие"),
                    ("холод", "blocks", "выживание")]:
        ctx.add_world(x, c, y)
    ctx.consolidate()

    sb = CounterfactualSandbox(ctx)
    print("  «что если» абляции (score = valence - λ):")
    for r in sb.simulate("выживание")[:3]:
        print(f"    без «{r['ablate']}»: risk={r['risk']}, valence={r['valence']:+.0f}, "
              f"score={r['score']}")
    print(f"  лучший вариант: {sb.best_action('выживание')}")

    # инвариант: один и тот же мотив в 2 эпизодах
    ep1 = [("выживание", "requires", "вода"), ("огонь", "blocks", "холод")]
    ep2 = [("дом", "requires", "фундамент"), ("дождь", "blocks", "дом")]
    miner = InvariantMiner()
    print("  инварианты (повторяются в 2/2 эпизодах):", miner.mine([ep1, ep2]))


if __name__ == "__main__":
    main()
