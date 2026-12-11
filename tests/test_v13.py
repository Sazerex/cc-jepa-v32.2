"""Смоук-тест v13 — масштаб памяти-графа: проверка приёмки.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v13.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v13_scale import (
    build, ram_bytes, indexed_recall, wave_recall, CompactMemory, DEG,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def test_indexed_recall_correct():
    sig, node_of_sig, _, _ = build(10 ** 5)
    qs = sig[:1000]
    assert np.array_equal(indexed_recall(node_of_sig, qs), np.arange(1000))


def test_recall_under_100ms():
    sig, node_of_sig, to, _ = build(10 ** 6)
    qs = np.random.default_rng(0).integers(0, 10 ** 6, 10 ** 5).astype(np.int64)
    t0 = time.perf_counter()
    indexed_recall(node_of_sig, qs)
    assert (time.perf_counter() - t0) < 0.1
    t0 = time.perf_counter()
    wave_recall(to, 0)
    assert (time.perf_counter() - t0) < 0.1


def test_incremental_insert_under_1s():
    mem = CompactMemory(10 ** 5 + 100)
    sig, node, to, rel = build(10 ** 5)
    mem.bulk_add(sig, to, rel)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    for k in range(100):
        mem.add_node(int(sig[-1]) + 1 + k, rng.integers(0, 10 ** 5, DEG))
    assert (time.perf_counter() - t0) < 1.0
    assert mem.n == 10 ** 5 + 100


def test_ram_under_32gb():
    sig, node_of_sig, to, rel = build(10 ** 7)
    assert ram_bytes(sig, node_of_sig, to, rel) < 32 * 10 ** 9


def test_wave_path_explainable():
    sig, node_of_sig, to, _ = build(10 ** 5)
    visited = wave_recall(to, 0, depth=2)
    assert len(visited) > 0
    assert all(isinstance(v, int) for v in visited)


def main() -> None:
    for name, fn in [
        ("Индексный recall корректен", test_indexed_recall_correct),
        ("Recall < 100 мс", test_recall_under_100ms),
        ("Вставка узла < 1 с", test_incremental_insert_under_1s),
        ("RAM < 32 ГБ на 10^7 узлов", test_ram_under_32gb),
        ("Путь волны читаем", test_wave_path_explainable),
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
