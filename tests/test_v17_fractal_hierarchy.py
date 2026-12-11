"""Смоук-тест v17.0 — рекурсивная фрактальная иерархия.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v17_fractal_hierarchy.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v17_hierarchy import build_fractal
from cc_jepa_bench.v17_fractal_hierarchy import recursive_factorize, flat_recall, fractal_recall

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    adj = build_fractal(4, 4)  # 1024 узла
    sizes, graphs = recursive_factorize(adj)

    def test_compression():
        assert sizes[-1] <= sizes[0] / 4, f"сжатие слабое {sizes}"

    def test_multi_level():
        assert len(sizes) >= 3, "менее 3 уровней"

    def test_fractal_faster():
        rng = np.random.RandomState(0)
        flat = np.mean([flat_recall(adj, int(rng.randint(1024)), int(rng.randint(1024)))
                        for _ in range(20)])
        frac = np.mean([fractal_recall(graphs, 0, 0, 4) for _ in range(20)])
        assert frac < flat, f"fractal {frac} не быстрее flat {flat}"

    for name, fn in [
        ("Рекурсивное сжатие >= 4x", test_compression),
        ("Многоуровневая иерархия (>=3)", test_multi_level),
        ("Фрактальный спуск быстрее плоского", test_fractal_faster),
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
