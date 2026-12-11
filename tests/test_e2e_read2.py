"""Смоук-тест — сквозной пайплайн на длинном тексте (масштабирование).

Требует Qwen3.5-4B. Если недоступна — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_e2e_read2.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_from_text, REL_VOCAB
from cc_jepa_bench.v15_text_graph import traverse
from cc_jepa_bench.e2e_read2 import TEXT, GROUND_TRUTH, QUERIES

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

    triples = extract_from_text(tok, model, TEXT)
    got = set((s, r, o) for s, r, o in triples if r in REL_VOCAB)
    recall = len(got & GROUND_TRUTH) / len(GROUND_TRUTH)

    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(s, r, o)
    correct = sum(1 for start, path, exp in QUERIES
                  if traverse(g, start, path)[1] == exp)

    def test_extraction():
        assert recall >= 0.8, f"recall {recall:.2f}"

    def test_qa():
        assert correct >= 5, f"QA {correct}/6"

    for name, fn in [
        ("Извлечение полнота >= 0.8 (20 фактов)", test_extraction),
        ("Multi-hop QA >= 5/6", test_qa),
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
