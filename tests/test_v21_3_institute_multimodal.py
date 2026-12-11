"""Смоук-тест v21.3 — «институт»: кросс-модальная дисамбигуация.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v21_3_institute_multimodal.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v21_3_institute_multimodal import (
    KNOWN_TRIPLES, SENSORY, SCHOOL, candidates_of, disambiguate,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    g = KnowledgeGraph()
    for s, r, o in KNOWN_TRIPLES:
        g.add(s, r, o)

    text_only = sum(1 for w, rel, obj, t, _ in SCHOOL
                    if candidates_of(g, rel, obj) and candidates_of(g, rel, obj)[0] == t)
    cross = 0
    for w, rel, obj, truth, sens in SCHOOL:
        cands = candidates_of(g, rel, obj)
        answer_of = None if sens else {"state": SENSORY[truth]["state"]}
        cross += (disambiguate(cands, sens, answer_of) == truth)

    def test_improvement():
        assert cross > text_only, f"{text_only} -> {cross}"

    def test_full_accuracy():
        assert cross == len(SCHOOL), f"{cross}/{len(SCHOOL)}"

    for name, fn in [
        ("Кросс-модальность лучше текста", test_improvement),
        ("Полная точность 100%", test_full_accuracy),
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
