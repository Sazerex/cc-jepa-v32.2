"""Смоук-тест v15 — активный диалог (разрешение неоднозначности).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_dialogue.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v15_dialogue import (
    ENTITIES, RELATIONS, FACTS, build_graph, traverse, SENSES_ENTITIES,
    SENSES_FACTS, SURFACE, clarify,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    ent = dict(ENTITIES)
    ent.update(SENSES_ENTITIES)
    g = build_graph()
    for s, r, o in SENSES_FACTS:
        g.add(s, r, o)

    senses = SURFACE["mouse"]
    q, ig, (r, o) = clarify("mouse", senses, g, ent)

    target = "mouse_animal"
    answer = "yes" if o in g.out.get(target, {}).get(r, []) else "no"
    keep = [s for s in senses if (o in g.out.get(s, {}).get(r, [])) == (answer == "yes")]

    def test_ambiguity():
        assert len(senses) == 2

    def test_information_gain():
        assert ig > 0.9, f"IG {ig:.3f}"

    def test_prunes_to_one():
        assert len(keep) == 1

    def test_final_answer():
        steps, ans = traverse(g, keep[0], ["eats"])
        assert ans == "grain"

    for name, fn in [
        ("Запрос неоднозначен (2 смысла)", test_ambiguity),
        ("Information Gain > 0.9 бит", test_information_gain),
        ("После вопроса остаётся 1 смысл", test_prunes_to_one),
        ("Итоговый ответ корректен", test_final_answer),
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
