"""Смоук-тест v12.5 — сшивка двух ИИ: проверка приёмки.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v12_5.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_5_stitch import (
    build_agent_a, build_agent_b, stitch, portals, reachable_roles, completeness,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def test_each_alone_insufficient():
    ga = build_agent_a(12)
    gb = build_agent_b(12)
    assert completeness(reachable_roles(ga, "sym_0")) == 0.5
    assert completeness(reachable_roles(gb, "sym_0")) == 0.0


def test_stitch_solves_full():
    gs = stitch(build_agent_a(12), build_agent_b(12))
    assert completeness(reachable_roles(gs, "sym_0")) == 1.0


def test_stitch_lossless():
    ga = build_agent_a(12)
    gb = build_agent_b(12)
    gs = stitch(ga, gb)
    assert gs.n_edges == ga.n_edges + gb.n_edges


def test_stitch_reversible():
    ga = build_agent_a(12)
    gb = build_agent_b(12)
    before = completeness(reachable_roles(ga, "sym_0"))
    stitch(ga, gb)
    assert completeness(reachable_roles(ga, "sym_0")) == before


def test_portals_are_remedies():
    ga = build_agent_a(12)
    gb = build_agent_b(12)
    p = portals(ga, gb)
    assert len(p) == 12
    assert all(x.startswith("remedy_") for x in p)


def main() -> None:
    for name, fn in [
        ("A и B в одиночку не решают задачу", test_each_alone_insufficient),
        ("Сшивка A+B решает полностью", test_stitch_solves_full),
        ("Сшивка без потерь (lossless)", test_stitch_lossless),
        ("Сшивка обратима (графы не тронуты)", test_stitch_reversible),
        ("Порталы = общие узлы remedy", test_portals_are_remedies),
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
