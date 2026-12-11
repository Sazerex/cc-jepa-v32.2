"""Смоук-тест v16 — автообучение (граф находит пробелы, LLM-учитель заполняет).

Требует Qwen3.5-4B. Если недоступна — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v16_autolearn.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher
from cc_jepa_bench.v16_autolearn import autolearn

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        tok, model = load_teacher()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: учитель недоступен ({e})")
        return

    g = KnowledgeGraph()
    g.add("dog", "is_a", "animal")
    white_spots = [("dog", "eats")]
    question_of = {("dog", "eats"): "What does a dog eat?"}

    log = autolearn(g, white_spots, question_of.get, tok, model)

    def test_filled():
        assert g.out.get("dog", {}).get("eats"), "пробел не заполнен"

    def test_log():
        assert len(log) == 1

    for name, fn in [
        ("LLM заполняет белое пятно", test_filled),
        ("Цикл отработал по всем пробелам", test_log),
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
