"""Смоук-тест v26.0 (Итерация 14) — публичные бенчмарки bAbI + ToMi (Zero-Shot).

Приёмка: accuracy >= 90% на bAbI (задачи 1/2/3/15/16) и ToMi; пик RAM минимален;
объяснимость (backtrace) ~100%. Изолированный граф на эпизод, 0 параметров, CPU.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v26_0_benchmarks.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v26_0_benchmarks import run_benchmarks

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    results, peak = run_benchmarks(n_per_task=40, n_tomi=200, seed=42)

    def test_babi_accuracy():
        for key in ("task1", "task2", "task3", "task15", "task16"):
            m = results["babi"][key]
            acc = m["correct"] / max(m["total"], 1)
            assert acc >= 0.90, f"{key}: {acc:.0%}"

    def test_tomi_accuracy():
        m = results["tomi"]
        acc = m["correct"] / max(m["total"], 1)
        assert acc >= 0.90, f"ToMi: {acc:.0%}"

    def test_ram_minimal():
        assert peak < 50 * 1024 * 1024, f"пик RAM {peak/1e6:.1f} МБ"

    def test_explainability():
        total = sum(m["explained"] for m in results["babi"].values()) + results["tomi"]["explained"]
        n = sum(m["total"] for m in results["babi"].values()) + results["tomi"]["total"]
        assert total / max(n, 1) >= 0.99, f"explainability {total/max(n,1):.0%}"

    for name, fn in [
        ("bAbI accuracy >= 90%", test_babi_accuracy),
        ("ToMi accuracy >= 90%", test_tomi_accuracy),
        ("RAM минимален", test_ram_minimal),
        ("Объяснимость ~100% (backtrace)", test_explainability),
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
