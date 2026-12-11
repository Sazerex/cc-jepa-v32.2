"""Смоук-тест v27.6 — фильтрация акторов в ActiveInference + консолидация памяти.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v27_6_consolidation.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
from cc_jepa_bench.v27_5_inference import ActiveInference
from cc_jepa_bench.v27_6_consolidation import ConsolidationEngine

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _ctx():
    ctx = CognitiveCortex()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "вода"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод"),
                    ("прохожий", "triggers", "камень")]:
        ctx.add_world(x, c, y)
    ctx.consolidate()
    return ctx


def main() -> None:
    ctx = _ctx()

    def test_actor_filtering():
        qs = ActiveInference().questions(ctx)
        # для субъекта действия «инженер» — вопрос про роль, а не причину
        assert any("Какова роль" in q and "инженер" in q for q in qs), qs
        assert not any("Что привело к «инженер»" in q for q in qs), "актор спрошен о причине"

    def test_consolidation():
        affect = AssociativeAffectEngine()
        affect.register_experience("успех", "огонь", "согрел")
        kept, faded = ConsolidationEngine(keep_frac=0.6).consolidate(ctx, affect)
        assert "выживание" in kept and "огонь" in kept, f"значимые потеряны: {kept}"
        assert "вода" in kept, f"базовый ресурс вода затух: {kept}"
        assert "камень" in faded and "прохожий" in faded, f"шум не затух: {faded}"

    for name, fn in [
        ("Фильтрация акторов: роль, а не причина", test_actor_filtering),
        ("Консолидация: значимые закрепляются, шум затухает", test_consolidation),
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
