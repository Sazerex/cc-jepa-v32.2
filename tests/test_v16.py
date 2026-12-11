"""Смоук-тест v16 — диссонанс, белые пятна, самоцелеполагание.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v16.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v16_dissonance import (
    Graph16, self_generated_queries, idle_consolidation,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def build():
    g = Graph16()
    g.add("apple", "has_color", "red", conf=3.0)
    g.add("apple", "has_color", "yellow", conf=0.3)
    g.add("cat", "eats", "fish", conf=3.0)
    g.add("horse", "eats", "grass", conf=0.2)
    return g


def main() -> None:
    def test_detects_dissonance():
        g = build()
        assert len(g.dissonance()) == 1

    def test_detects_white_spots():
        g = build()
        assert len(g.white_spots()) == 2

    def test_resolves():
        g = build()
        idle_consolidation(g)
        assert len(g.dissonance()) == 0
        assert g.out["apple"]["has_color"] == {"red": 3.0}

    def test_stopper_terminates():
        g = build()
        log = idle_consolidation(g, max_steps=20)
        assert len(log) <= 20

    for name, fn in [
        ("Детектор находит диссонанс", test_detects_dissonance),
        ("Детектор находит белые пятна", test_detects_white_spots),
        ("Разрешение диссонанса и подтверждение пятен", test_resolves),
        ("Критерий остановки срабатывает", test_stopper_terminates),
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
