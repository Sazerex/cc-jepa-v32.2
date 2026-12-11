"""Смоук-тест v15 — чтение новых фактов и доращивание графа.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_reading.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_reading import (
    NEW_ENTITIES, NEW_FACTS, relation_prototypes, infer_relation,
)
from cc_jepa_bench.v15_text_graph import (
    load_text_encoder, embed, ENTITIES, RELATIONS, FACTS, build_graph, traverse,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        tok, model = load_text_encoder()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: энкодер недоступен ({e})")
        return

    all_ent = dict(ENTITIES)
    all_ent.update(NEW_ENTITIES)
    keys = list(all_ent)
    emb = embed(tok, model, [all_ent[k][0] for k in keys])
    emb = {k: emb[i] for i, k in enumerate(keys)}

    rel_vec = relation_prototypes(emb, FACTS)
    g = build_graph()

    preds = [infer_relation(emb[s], emb[o], rel_vec) for s, r, o in NEW_FACTS]
    acc = sum(1 for (s, r, o), p in zip(NEW_FACTS, preds) if p == r) / len(NEW_FACTS)

    for s, r, o in NEW_FACTS:
        g.add(s, infer_relation(emb[s], emb[o], rel_vec), o)

    def test_relation_above_chance():
        assert acc > 0.5, f"relation acc {acc:.3f}"

    def test_graph_grows():
        assert g.n_edges > len(FACTS), "граф не вырос"

    def test_new_question_answerable():
        steps, ans = traverse(g, "bird", ["eats"])
        assert ans == "grain"

    for name, fn in [
        ("Вывод отношения лучше случая (>0.5)", test_relation_above_chance),
        ("Граф растёт при чтении", test_graph_grows),
        ("Новый вопрос отвечаем после чтения", test_new_question_answerable),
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
