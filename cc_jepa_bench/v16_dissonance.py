"""CC-JEPA v16 — когнитивный диссонанс, белые пятна, самоцелеполагание.

Переход из реактивного режима в проактивный: система в простое (Idle) сама
находит противоречия («диссонанс») и непроверенные связи («белые пятна»),
формулирует внутренние цели (Self-Generated Queries), подтверждает их 1 битом
и чинит граф, с критерием остановки. Без backprop, CPU.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v16_dissonance.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class Graph16:
    """Граф с уверенностью рёбер (число подтверждений 1-битом)."""

    def __init__(self):
        self.out = {}  # node -> rel -> {obj: confidence}

    def add(self, s, r, o, conf=1.0):
        self.out.setdefault(s, {}).setdefault(r, {})
        self.out[s][r][o] = self.out[s][r].get(o, 0.0) + conf

    def dissonance(self):
        """Узлы с >=2 разными объектами на одно отношение (противоречие)."""
        return [(s, r, objs) for s in self.out for r, objs in self.out[s].items()
                if len(objs) >= 2]

    def white_spots(self, thr=0.5):
        """Непроверенные связи (уверенность ниже порога)."""
        return [(s, r, o, c) for s in self.out for r, objs in self.out[s].items()
                for o, c in objs.items() if c < thr]

    def resolve_dissonance(self):
        """Оставить на каждое отношение объект с максимальной уверенностью."""
        removed = 0
        for s, r, objs in self.dissonance():
            best = max(objs, key=objs.get)
            for o in list(objs):
                if o != best:
                    del objs[o]
                    removed += 1
        return removed

    def confirm(self, s, r, o, delta=1.0):
        """1 бит подтверждения от «учителя»/проверки -> растёт уверенность."""
        self.out.setdefault(s, {}).setdefault(r, {})
        self.out[s][r][o] = self.out[s][r].get(o, 0.0) + delta


def self_generated_queries(g):
    qs = []
    for s, r, objs in g.dissonance():
        qs.append(f"«{s}» {r}: что истинно из {list(objs)}?")
    for s, r, o, c in g.white_spots():
        qs.append(f"«{s}» {r} {o}: подтвердить (уверенность {c:.1f})?")
    return qs


def idle_consolidation(g, max_steps=20):
    """Цикл любопытства с критерием остановки: пока есть диссонанс/пятна."""
    log = []
    for _ in range(max_steps):
        qs = self_generated_queries(g)
        if not qs:
            break
        log.append(qs)
        # «спросить»: разрешаем диссонанс (оставляем сильнейшее) и подтверждаем пятна
        n_removed = g.resolve_dissonance()
        for s, r, o, c in g.white_spots():
            g.confirm(s, r, o, delta=2.0)
    return log


def main():
    print("CC-JEPA v16 — диссонанс, белые пятна, самоцелеполагание\n")
    g = Graph16()
    # база (уверенная) + внесённое противоречие + белое пятно
    g.add("apple", "has_color", "red", conf=3.0)
    g.add("apple", "has_color", "yellow", conf=0.3)   # диссонанс (ложное)
    g.add("cat", "eats", "fish", conf=3.0)
    g.add("horse", "eats", "grass", conf=0.2)          # белое пятно (непроверено)

    print(f"  до: диссонансов={len(g.dissonance())}  белых пятен={len(g.white_spots())}")
    print("  внутренние цели:")
    for q in self_generated_queries(g):
        print(f"    - {q}")

    log = idle_consolidation(g)
    print(f"  шагов цикла любопытства: {len(log)}")
    print(f"  после: диссонансов={len(g.dissonance())}  "
          f"белых пятен={len(g.white_spots())}")
    print(f"  итог apple.has_color = {g.out['apple']['has_color']}  "
          f"horse.eats = {g.out['horse']['eats']}")


if __name__ == "__main__":
    main()
