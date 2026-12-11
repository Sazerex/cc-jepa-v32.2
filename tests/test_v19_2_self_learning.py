"""Смоук-тест v19.2/Итерация 7 — самообучение 3-канального парсера + санитария.

Приёмка:
  * SelfLearningCausalParser учится паттернам (глагол-мост, канал) у учителя,
    иммунный фильтр частоты, кривая согласованности растёт;
  * санитария узлов: краевая пунктуация и функциональные слова отсекаются.

Чисто CPU, без LLM (mock-эталон учителя).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v19_2_self_learning.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v19_1_self_learning_parser import (
    SelfLearningCausalParser, _head, stem_match,
)
from cc_jepa_bench.v23_3_integration import sanitize_node
from cc_jepa_bench.v23_2_wave import find_goal

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- 1. санитария _head ---
    def test_head_sanitized():
        assert _head("oh dear!") == "dear"
        assert _head("earlier,") == "earlier"
        assert _head("romulus.") == "romulus"

    # --- 2. санитария функциональных слов ---
    def test_sanitize_function_words():
        assert sanitize_node("to") is None
        assert sanitize_node("for") is None
        assert sanitize_node("water") == "water"
        assert sanitize_node("dear!") == "dear"

    # --- 3. парсер учится паттернам ---
    def test_parser_learns():
        p = SelfLearningCausalParser(min_freq=2)
        text = ("To make a shelter you need wood. To make a fire you need wood. "
                "Iron requires a furnace. Water prevents dehydration. "
                "To make a boat you need wood.")
        teacher = [("shelter", "requires", "wood"), ("fire", "requires", "wood"),
                   ("iron", "requires", "furnace"), ("water", "blocks", "dehydration"),
                   ("boat", "requires", "wood")]
        p.learn(text, teacher)
        assert ("need", "requires") in p.patterns
        assert p.patterns[("need", "requires")] >= 3

    # --- 4. кривая согласованности растёт с примерами ---
    def test_consistency_curve():
        p1 = SelfLearningCausalParser(min_freq=2)
        t1 = ("To make a shelter you need wood. Iron requires a furnace. "
              "Water prevents dehydration.")
        p1.learn(t1, [("shelter", "requires", "wood"),
                      ("iron", "requires", "furnace"),
                      ("water", "blocks", "dehydration")])
        c1 = p1.consistency()
        p2 = SelfLearningCausalParser(min_freq=2)
        t2 = ("To make a shelter you need wood. To make a fire you need wood. "
              "To make a boat you need wood. Iron requires a furnace. "
              "Water prevents dehydration.")
        p2.learn(t2, [("shelter", "requires", "wood"), ("fire", "requires", "wood"),
                      ("boat", "requires", "wood"), ("iron", "requires", "furnace"),
                      ("water", "blocks", "dehydration")])
        c2 = p2.consistency()
        assert c2 >= c1, f"кривая не растёт: {c1} -> {c2}"

    # --- 5. extract использует выученные паттерны ---
    def test_extract_uses_patterns():
        p = SelfLearningCausalParser(min_freq=2)
        text = ("To make a shelter you need wood. To make a fire you need wood. "
                "To make a boat you need wood.")
        p.learn(text, [("shelter", "requires", "wood"), ("fire", "requires", "wood"),
                       ("boat", "requires", "wood")])
        out = p.extract("To make a raft you need wood.")
        assert any(y == "wood" and c == "requires" for _x, c, y in out)

    # --- 6. мягкое выравнивание словоформ ---
    def test_fuzzy_match():
        assert stem_match("лиса", "лисица"), "лиса↔лисица не совпали"
        assert stem_match("settlers", "settler"), "settlers↔settler"
        assert stem_match("survive", "survival"), "survive↔survival"
        assert stem_match("rescue", "rescued"), "rescue↔rescued"

    # --- 7. find_goal находит цель по стему ---
    def test_find_goal():
        edges = [("survival", "requires", "water"), ("water", "blocks", "death")]
        assert find_goal(edges, "survive") == "survival"
        assert find_goal(edges, "water") == "water"
        assert find_goal(edges, "fire") is None

    for name, fn in [
        ("_head очищает краевую пунктуацию", test_head_sanitized),
        ("sanitize_node отсекает функциональные слова", test_sanitize_function_words),
        ("Парсер учит (глагол-мост, канал)", test_parser_learns),
        ("Кривая согласованности растёт", test_consistency_curve),
        ("extract использует выученные паттерны", test_extract_uses_patterns),
        ("Мягкое выравнивание словоформ", test_fuzzy_match),
        ("find_goal находит цель по стему", test_find_goal),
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
