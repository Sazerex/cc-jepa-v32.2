"""Смоук-тест v17 — рекурсивная факторизация (crux).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v17.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v17_hierarchy import build_fractal, recursive_compress, wl_refine

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    def test_node_count():
        for d in (1, 2, 3):
            adj = build_fractal(d, 4)
            assert len(adj) == 4 ** (d + 1)

    def test_symmetry_exists():
        adj = build_fractal(2, 4)
        color = wl_refine(adj)
        assert len(set(color)) < len(adj), "нет симметрии"

    def test_exponential_compression():
        for d in (2, 3):
            adj = build_fractal(d, 4)
            sizes = recursive_compress(adj)
            n = 4 ** (d + 1)
            assert sizes[-1] <= n / 4, f"сжатие слабое: {sizes}"

    def test_recursive_collapse():
        adj = build_fractal(3, 4)
        sizes = recursive_compress(adj)
        assert sizes[0] == 256 and sizes[-1] < 10

    for name, fn in [
        ("Число узлов = 4^(depth+1)", test_node_count),
        ("WL находит симметрию", test_symmetry_exists),
        ("Экспоненциальное сжатие (>= 4x)", test_exponential_compression),
        ("Рекурсивное схлопывание до O(1)", test_recursive_collapse),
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
