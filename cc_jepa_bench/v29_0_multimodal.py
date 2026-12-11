"""CC-JEPA v29.0 — 12-канальный мультимодальный базис (0-LLM / Pure CPU).

К 3 динамическим (requires/triggers/blocks) + 5 структурным (is_a/part_of/located_at/
used_for/motivated_by) добавляются 4 фундаментальных канала:

  * temporal_rel      — до/во время/после/длительность (временная топология событий);
  * spatial_rel       — траектория/сближение/внутри/столкновение + spatiotemporal_span
                        (координаты+таймкод) — готовность к видео (JEPA-паттерны движения);
  * believes          — рекурсивные убеждения 1/2/3-го порядка;
  * analogous_to      — междоменный структурный изоморфизм (физика<->биология<->экономика).

Компоненты: RecursiveTheoryOfMind, AnalogyMiner, SpatiotemporalTracker.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v29_0_multimodal.py
"""

from __future__ import annotations

import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


class RecursiveTheoryOfMind:
    """Рекурсивные убеждения 1/2/3-го порядка («A знает, что B полагает X»)."""

    def __init__(self):
        self.beliefs = []  # {"agent", "order", "about", "content"}

    def add(self, agent, content, order=1, about=None):
        self.beliefs.append({"agent": agent, "order": order,
                             "about": about, "content": content})

    def second_order(self, a, b, x):
        """2-й порядок: A знает, что B полагает X."""
        self.add(a, x, order=2, about=b)
        return f"{a} знает, что {b} полагает {x}"

    def third_order(self, c, a, b, x):
        """3-й порядок: C знает, что A знает, что B полагает X."""
        self.add(c, x, order=3, about=(a, b))
        return f"{c} знает, что {a} знает, что {b} полагает {x}"

    def max_order(self):
        return max((b["order"] for b in self.beliefs), default=0)


class AnalogyMiner:
    """analogous_to: структурный изоморфизм подграфов в разных доменах (entity-agnostic)."""

    @staticmethod
    def signature(edges):
        """Сигнатура: (канал, trend) — имена сущностей абстрагируются."""
        sig = frozenset((c, e.get("trend", 0)) for x, c, y, e in edges)
        return sig

    def find_analogies(self, graphs):
        """graphs: {domain_label: [(x, c, y, {trend})]}. Возвращает {sig: [domains]}."""
        by_sig = defaultdict(list)
        for label, edges in graphs.items():
            by_sig[self.signature(edges)].append(label)
        return {sig: labels for sig, labels in by_sig.items() if len(labels) >= 2}


class SpatiotemporalTracker:
    """spatial_rel + spatiotemporal_span: трекинг объектов и прогноз столкновения."""

    def __init__(self):
        self.objects = {}   # obj -> {"x":..., "y":..., "t":...}

    def update(self, obj, x, y, t):
        prev = self.objects.get(obj)
        self.objects[obj] = {"x": x, "y": y, "t": t}
        return prev

    def distance(self, a, b):
        pa, pb = self.objects.get(a), self.objects.get(b)
        if not pa or not pb:
            return None
        return math.hypot(pa["x"] - pb["x"], pa["y"] - pb["y"])

    def predict_collision(self, a, b, threshold=1.0):
        """Сближение ниже порога -> столкновение -> λ-риск растёт."""
        d = self.distance(a, b)
        if d is None:
            return {"collision": False, "distance": None, "lambda": 0.0}
        # риск столкновения: чем ближе, тем выше λ (растёт при сближении)
        lam = max(0.0, 1.0 - d / (threshold * 2.0))
        return {"collision": d <= threshold, "distance": round(d, 2),
                "lambda": round(lam, 2)}

    def spatial_rel(self, a, b):
        """Отношение: inside / approaching / far — по расстоянию."""
        d = self.distance(a, b)
        if d is None:
            return "unknown"
        if d < 0.5:
            return "inside"
        if d < 2.0:
            return "approaching"
        return "far"


def main():
    print("CC-JEPA v29.0 — 12-канальный базис\n")

    # --- рекурсивный ToM ---
    tom = RecursiveTheoryOfMind()
    print("=== Рекурсивный Theory of Mind ===")
    print(" ", tom.second_order("Анна", "Борис", "мяч в корзине"))
    print(" ", tom.third_order("Вера", "Анна", "Борис", "мяч в корзине"))
    print(f"  максимальный порядок: {tom.max_order()}")

    # --- аналогия (analogous_to) ---
    am = AnalogyMiner()
    graphs = {
        "физика": [("тепло", "triggers", "поток", {"trend": 1}),
                   ("поток", "triggers", "передача", {"trend": 1})],
        "биология": [("кровь", "triggers", "поток", {"trend": 1}),
                     ("поток", "triggers", "циркуляция", {"trend": 1})],
        "экономика": [("деньги", "triggers", "поток", {"trend": 1}),
                      ("поток", "triggers", "оборот", {"trend": 1})],
    }
    print("\n=== Analogous_to (структурный изоморфизм) ===")
    for sig, domains in am.find_analogies(graphs).items():
        print(f"  мотив «{' → '.join(c for c, _ in sorted(sig))}» объединяет: {domains}")

    # --- пространственно-временная сцена ---
    st = SpatiotemporalTracker()
    print("\n=== Spatiotemporal (сближение -> столкновение) ===")
    st.update("мяч", 0.0, 0.0, 0)
    st.update("стена", 5.0, 0.0, 0)
    for t in range(1, 5):
        st.update("мяч", float(t), 0.0, t)
        p = st.predict_collision("мяч", "стена", threshold=1.0)
        print(f"  t={t}: dist={p['distance']}, collision={p['collision']}, λ={p['lambda']}")


if __name__ == "__main__":
    main()
