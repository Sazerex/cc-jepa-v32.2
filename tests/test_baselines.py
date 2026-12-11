"""Смоук-тест — сравнительный бенчмарк CC-JEPA vs бейзлайны (Ось A).

Требует кэша CIFAR-100 признаков (data/cifar100_dinov2.npz). Если нет — SKIP.
Проверяет главный вывод: CC-JEPA превосходит бейзлайны по точности и забыванию.

Запуск:  .venv\\Scripts\\python.exe tests\\test_baselines.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.baselines_eval import (
    CACHE100, get_cifar100_features, run_baseline, run_ccjepa, metrics,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if not os.path.exists(CACHE100):
        print("SKIP: нет кэша CIFAR-100 (запустите cc_jepa_bench\\baselines_eval.py)")
        return

    tr_f, tr_y, te_f, te_y = get_cifar100_features()
    seed = 0

    R_naive = run_baseline(tr_f, tr_y, te_f, te_y, "naive", seed)
    R_replay = run_baseline(tr_f, tr_y, te_f, te_y, "replay", seed)
    R_ccj, _ = run_ccjepa(tr_f, tr_y, te_f, te_y, seed)

    a_n, b_n, _ = metrics(R_naive)
    a_r, b_r, _ = metrics(R_replay)
    a_c, b_c, _ = metrics(R_ccj)

    def test_ccjepa_best():
        assert a_c > a_r > a_n, f"acc {a_n:.3f} {a_r:.3f} {a_c:.3f}"

    def test_ccjepa_high_acc():
        assert a_c > 0.7, f"ccjepa acc {a_c:.3f}"

    def test_ccjepa_no_forgetting():
        assert b_c > -0.1, f"ccjepa BWT {b_c:+.3f}"

    def test_naive_forgets():
        assert b_n < -0.2, f"naive BWT {b_n:+.3f}"

    for name, fn in [
        ("CC-JEPA точнее replay > naive", test_ccjepa_best),
        ("CC-JEPA avg_acc > 0.7", test_ccjepa_high_acc),
        ("CC-JEPA BWT > -0.1 (почти нет забывания)", test_ccjepa_no_forgetting),
        ("Naive катастрофически забывает (BWT < -0.2)", test_naive_forgets),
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
