"""Смоук-тест v27.5 — Active Inference (вопрос по gap) + Spreading Activation (ACT-R).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v27_5_inference.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_5_inference import ActiveInference, SpreadingActivation

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _ctx():
    ctx = CognitiveCortex()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("выживание", "requires", "вода"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод")]:
        ctx.add_world(x, c, y)
    ctx.consolidate()
    return ctx


def main() -> None:
    ctx = _ctx()

    def test_active_inference():
        qs = ActiveInference().questions(ctx)
        assert qs, "нет вопросов по пробелам"
        assert any("Откуда взять" in q for q in qs), "нет вопроса про базовый ресурс"

    def test_spreading_activation():
        ranked = SpreadingActivation().activate(ctx, "выживание")
        assert ranked, "нет ассоциаций"
        nodes = [n for n, _a in ranked]
        assert "огонь" in nodes and "вода" in nodes, f"ассоциации: {nodes}"
        # затухание: чем дальше, тем слабее
        act = dict(ranked)
        assert act.get("огонь", 0) >= act.get("холод", 0), "нет затухания"

    for name, fn in [
        ("Active Inference: вопрос по gap", test_active_inference),
        ("Spreading Activation: ассоциативный recall", test_spreading_activation),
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
