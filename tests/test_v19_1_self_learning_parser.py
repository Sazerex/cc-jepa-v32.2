"""Смоук-тест v19.1 — dependency-path экстрактор (spaCy, CPU).

Требует spaCy + en_core_web_sm. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v19_1_self_learning_parser.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v19_1_self_learning_parser import extract_svo

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: spaCy недоступен ({e})")
        return

    text = ("The cat eats fish. Fish live in water. Water evaporates from the ocean. "
            "Heat is absorbed by evaporation. Plants need sunlight.")
    triples, patterns, protos = extract_svo(nlp, text)

    def test_extracts():
        assert len(triples) >= 5, f"троек {len(triples)}"

    def test_prototypes():
        assert len(patterns) >= 2, f"путей {len(patterns)}"

    def test_known_facts():
        pairs = {(s.lower(), o.lower()) for s, r, o in triples}
        assert ("cat", "fish") in pairs or ("water", "ocean") in pairs

    for name, fn in [
        ("Dependency-path извлекает >= 5 троек", test_extracts),
        ("L1-прототипы путей >= 2", test_prototypes),
        ("Известный факт присутствует", test_known_facts),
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
