"""Смоук-тест — Ollama-учитель (Qwen3.8-27B) как экстрактор.

Требует Ollama с qwen3.8-27b. Если недоступен — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_ollama_teacher.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.ollama_teacher import extract_heads_ollama, ollama_generate

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        ollama_generate("Say OK", num_predict=10)
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: Ollama недоступен ({e})")
        return

    text = "The cat is a mammal. Mammals are animals. The cat eats fish. Fish live in water."
    triples, _ = extract_heads_ollama(text)

    def test_extracts():
        assert len(triples) >= 3, f"троек {len(triples)}"

    def test_known_fact():
        pairs = {(s, o) for s, hs, r, o, ho in triples}
        assert ("cat", "fish") in pairs or ("cat", "mammal") in pairs

    for name, fn in [
        ("Ollama извлекает >= 3 тройки", test_extracts),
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
