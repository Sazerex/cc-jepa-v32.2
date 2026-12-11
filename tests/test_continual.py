"""Смоук-тест — непрерывный рост без забывания.

Требует кэша DINOv2-признаков (data/cifar10_dinov2.npz). Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_continual.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v11_6_real_encoder import CACHE, load_cifar10, _subsample
from cc_jepa_bench.continual_grounding import incremental_eval, recluster_baseline

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if not os.path.exists(CACHE):
        print("SKIP: нет кэша признаков (запустите cc_jepa_bench\\run_v11_6.py)")
        return

    train_x, train_y, test_x, test_y = load_cifar10()
    tr_idx = _subsample(train_y, 250, 0)
    te_idx = _subsample(test_y, 100, 0)
    d = np.load(CACHE)
    tr_f = d["train_f"]; te_f = d["test_f"]
    tr_by_cls = [tr_f[np.where(train_y[tr_idx] == c)[0]] for c in range(10)]
    te_by_cls = [te_f[np.where(test_y[te_idx] == c)[0]] for c in range(10)]

    per_class, add_us, frozen_ok = incremental_eval(tr_by_cls, te_by_cls)
    learned_at = [per_class[c, c] for c in range(10)]
    final_at = [per_class[c, 9] for c in range(10)]
    drift = max(abs(final_at[c] - learned_at[c]) for c in range(10))
    final_acc = sum(final_at) / 10

    def test_frozen():
        assert frozen_ok, "центроиды должны быть append-only"

    def test_small_drift():
        assert drift < 0.2, f"drift {drift:.3f}"

    def test_high_final_acc():
        assert final_acc > 0.9, f"final acc {final_acc:.3f}"

    def test_o1_add():
        assert np.mean(add_us) < 1000, f"add {np.mean(add_us):.1f} us"

    def test_recluster_grows():
        _, rec_times = recluster_baseline(tr_by_cls, te_by_cls)
        assert rec_times[-1] > 10 * rec_times[0], "время не растёт"

    for name, fn in [
        ("Память append-only (нет забывания структуры)", test_frozen),
        ("Сдвиг обобщения мал (< 0.2)", test_small_drift),
        ("Итоговая точность > 0.9", test_high_final_acc),
        ("Добавление понятия O(1) (< 1 мс)", test_o1_add),
        ("Пере-кластеризация растёт по времени", test_recluster_grows),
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
