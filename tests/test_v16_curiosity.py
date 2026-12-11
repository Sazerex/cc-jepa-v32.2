"""Смоук-тест v16.0 — Self-Driven Curiosity.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v16_curiosity.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v16_curiosity import (
    make_incomplete, build, open_frontiers, hazards, incomplete_schemas,
    rank, resolve_with_pool, qa_accuracy, QUERIES, ALL_FACTS,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    keep, removed = make_incomplete()
    g = build(keep)
    before = qa_accuracy(g, QUERIES)

    hz = hazards(g)
    of = open_frontiers(g)
    isc = incomplete_schemas(g)
    anomalies = [(n,) for n in of] + hz + isc
    doc_pool = set(ALL_FACTS)
    for a in rank(anomalies, g):
        resolve_with_pool(g, a, doc_pool)
    after = qa_accuracy(g, QUERIES)

    def test_contradictions_found():
        assert len(hz) == 2, f"противоречий {len(hz)}"

    def test_qa_no_regression():
        assert after >= before, f"QA {before} -> {after}"

    def test_some_filled():
        assert len(of) + len(isc) > 0

    for name, fn in [
        ("Обе противоречия найдены", test_contradictions_found),
        ("QA не деградирует", test_qa_no_regression),
        ("Аномалии обнаружены", test_some_filled),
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
