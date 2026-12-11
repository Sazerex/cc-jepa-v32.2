"""Смоук-тест v15 — локальный LLM-учитель (Qwen3.5-4B) как экстрактор.

Требует Qwen3.5-4B (~8 ГБ). Если модель недоступна — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_llm_teacher.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_triples, REL_VOCAB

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

    text = "The cat is an animal. Cats eat fish. Fish live in water."
    triples, _ = extract_triples(tok, model, text)

    def test_extracts():
        assert len(triples) >= 3, f"извлечено {len(triples)}"

    def test_relations_valid():
        assert all(r in REL_VOCAB for _, r, _ in triples), triples

    def test_known_fact():
        pairs = {(s, o) for s, r, o in triples}
        assert ("cat", "fish") in pairs or ("cat", "animal") in pairs

    for name, fn in [
        ("LLM извлекает >= 3 тройки", test_extracts),
        ("Отношения в словаре", test_relations_valid),
        ("Известный факт присутствует", test_known_fact),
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
