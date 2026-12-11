"""Смоук-тест — сенсомоторное заземление.

Запуск:  .venv\\Scripts\\python.exe tests\\test_sensorimotor.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.sensorimotor_grounding import run

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    r = run()

    def test_purity():
        assert r["purity"] > 0.95, f"purity {r['purity']:.3f}"

    def test_prediction():
        assert r["pred_fam_acc"] > 0.9, f"fam acc {r['pred_fam_acc']:.3f}"
        assert r["pred_mae"] < 0.1, f"mae {r['pred_mae']:.3f}"

    def test_compression():
        assert r["compression"] >= 8

    def test_o1_add():
        assert r["add_us"] < 1000

    for name, fn in [
        ("Поведенческие кластеры чисты (>0.95)", test_purity),
        ("Предсказание ненаблюдавшихся действий", test_prediction),
        ("Сжатие >= 8x", test_compression),
        ("Новое понятие O(1)", test_o1_add),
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
