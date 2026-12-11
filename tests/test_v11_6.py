"""Смоук-тест v11.6 — реальный энкодер (CIFAR-10 + CLIP).

Требует кэша признаков (data/cifar10_clip.npz), создаваемого при первом запуске
run_v11_6.py. Если кэша/модели нет — пропускается (SKIP).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v11_6.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v11_6_real_encoder import CACHE, run

RESULTS: list[tuple[str, bool, str]] = []
SKIPPED = False


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    global SKIPPED
    if not os.path.exists(CACHE):
        SKIPPED = True
        print("SKIP: нет кэша признаков (запустите cc_jepa_bench\\run_v11_6.py)")
        return

    r = run()

    def test_accuracy():
        assert r["acc"][1] > 0.9, f"ru accuracy {r['acc'][1]:.3f}"

    def test_three_languages():
        assert r["acc"][0] == r["acc"][1] == r["acc"][2]

    def test_prototypes():
        assert r["n_protos"] == 10

    def test_purity():
        assert r["purity"] > 0.6

    for name, fn in [
        ("Картинка -> слово (ru) > 0.9", test_accuracy),
        ("Три языка дают одинаковую точность", test_three_languages),
        ("10 визуальных прототипов", test_prototypes),
        ("Чистота кластеров > 0.6", test_purity),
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
