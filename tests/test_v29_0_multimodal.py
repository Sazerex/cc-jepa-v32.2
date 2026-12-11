"""Смоук-тест v29.0 — 12-канальный базис (ToM рекурсивный + аналогии + spatiotemporal).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v29_0_multimodal.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_5_inference import SpreadingActivation
from cc_jepa_bench.v29_0_multimodal import (
    RecursiveTheoryOfMind, AnalogyMiner, SpatiotemporalTracker,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    def test_recursive_tom():
        tom = RecursiveTheoryOfMind()
        tom.second_order("Анна", "Борис", "мяч в корзине")
        tom.third_order("Вера", "Анна", "Борис", "мяч в корзине")
        assert tom.max_order() == 3

    def test_analogy():
        graphs = {
            "физика": [("тепло", "triggers", "поток", {"trend": 1}),
                       ("поток", "triggers", "передача", {"trend": 1})],
            "биология": [("кровь", "triggers", "поток", {"trend": 1}),
                         ("поток", "triggers", "циркуляция", {"trend": 1})],
            "экономика": [("деньги", "triggers", "поток", {"trend": 1}),
                          ("поток", "triggers", "оборот", {"trend": 1})],
        }
        analogies = AnalogyMiner().find_analogies(graphs)
        assert analogies, "аналогия не найдена"
        assert any(len(domains) >= 2 for domains in analogies.values())

    def test_spatiotemporal():
        st = SpatiotemporalTracker()
        st.update("мяч", 0.0, 0.0, 0)
        st.update("стена", 5.0, 0.0, 0)
        st.update("мяч", 1.0, 0.0, 1)
        p = st.predict_collision("мяч", "стена", threshold=1.0)
        assert p["distance"] is not None
        st.update("мяч", 4.5, 0.0, 2)
        p2 = st.predict_collision("мяч", "стена", threshold=1.0)
        assert p2["collision"] and p2["lambda"] > 0, p2

    def test_hyperedge_projection():
        ctx = CognitiveCortex()
        ctx.add_hyperedge(["препарат", "фермент"], "blocks", condition="pH<7", trend=-1)
        assert len(ctx.hyperedges) == 1
        h = ctx.hyperedges[0]
        assert h["condition"] == "pH<7" and h["trend"] == -1

    def test_asymmetric_inheritance():
        ctx = CognitiveCortex()
        ctx.add_ontology_edge("антибиотик", "is_a", "препарат")
        ctx.consolidate()
        up = dict(SpreadingActivation().activate(ctx, "антибиотик"))
        down = dict(SpreadingActivation().activate(ctx, "препарат"))
        # вверх (частное->общее) сильнее, чем вниз (общее->частное)
        assert up.get("препарат", 0) > down.get("антибиотик", 0), (up, down)

    for name, fn in [
        ("Рекурсивный ToM (2-й/3-й порядок)", test_recursive_tom),
        ("Analogous_to: междисциплинарный изоморфизм", test_analogy),
        ("Spatiotemporal: сближение -> λ", test_spatiotemporal),
        ("HyperEdge в кортексе", test_hyperedge_projection),
        ("Асимметричное наследование is_a", test_asymmetric_inheritance),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    print("=" * 60)
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
