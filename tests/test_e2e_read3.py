"""Смоук-тест — сквозной пайплайн на реальной статье (Wikipedia).

Требует Qwen3.5-4B и сеть. Если недоступно — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_e2e_read3.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, extract_from_text
from cc_jepa_bench.e2e_read3 import fetch_wikipedia, KEY_ENTITIES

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
        text = fetch_wikipedia("Water cycle", max_chars=3000)
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: учитель/сеть недоступны ({e})")
        return

    triples = extract_from_text(tok, model, text)
    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(s, r, o)
    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    cov = sum(1 for e in KEY_ENTITIES if e in nodes)

    def test_extracts_many():
        assert len(triples) > 20, f"троек {len(triples)}"

    def test_graph_grows():
        assert len(nodes) > 20, f"узлов {len(nodes)}"

    def test_coverage():
        assert cov >= 5, f"покрытие {cov}/10"

    for name, fn in [
        ("Извлекает > 20 троек из реального текста", test_extracts_many),
        ("Граф > 20 узлов", test_graph_grows),
        ("Ключевые понятия покрыты (>=5/10)", test_coverage),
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
