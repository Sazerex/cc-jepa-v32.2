"""Смоук-тест v22.0 — ActiveAdvisor (Information Gain + Rollout + Backtrace).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v22_advisor.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v22_advisor import ActiveAdvisor, DEPENDENCIES

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    adv = ActiveAdvisor(DEPENDENCIES)

    def test_subgraph():
        assert adv.transitive_prereqs("shelter") == {"wood", "axe", "iron", "furnace"}

    def test_info_gain():
        assert adv.info_gain("wood") > adv.info_gain("axe")

    def test_rollout_rejects():
        adv.known = {"furnace", "iron"}
        valid, backtrace, alt = adv.rollout("shelter", {"wood"})
        assert valid is False and "axe" in backtrace and alt is not None

    def test_rollout_accepts():
        adv.known = {"furnace", "iron"}
        valid, _, _ = adv.rollout("shelter", {"wood", "axe"})
        assert valid is True

    for name, fn in [
        ("Цель разворачивается в подграф предпосылок", test_subgraph),
        ("Information Gain ранжирует узлы", test_info_gain),
        ("Rollout отклоняет неверный план + backtrace", test_rollout_rejects),
        ("Rollout принимает верный план", test_rollout_accepts),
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
