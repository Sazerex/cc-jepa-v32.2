"""Смоук-тест v15 — реальные примеры отношений из ConceptNet.

Требует кэша (data/conceptnet_subset.json) и энкодера. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_conceptnet.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_conceptnet import (
    CACHE, TARGET_RELS, build_model, evaluate,
)
from cc_jepa_bench.v15_text_graph import load_text_encoder, embed

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if not os.path.exists(CACHE):
        print("SKIP: нет кэша ConceptNet (запустите cc_jepa_bench\\v15_conceptnet.py)")
        return
    try:
        tok, model = load_text_encoder()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: энкодер недоступен ({e})")
        return

    import json
    collected = json.load(open(CACHE, encoding="utf-8"))

    def enc(texts):
        return embed(tok, model, list(texts))

    proto = None
    X, Y, test = build_model(collected, enc)
    acc, per = evaluate(X, Y, test, enc, k=5)

    def test_above_chance():
        assert acc > 0.4, f"acc {acc:.3f}"

    def test_is_a_strong():
        assert per["is_a"] > 0.7, f"is_a {per['is_a']:.3f}"

    def test_all_relations_present():
        assert set(collected.keys()) == set(TARGET_RELS.values())

    for name, fn in [
        ("Точность вывода > 0.4 (шанс 0.125)", test_above_chance),
        ("is_a выводится сильно (>0.7)", test_is_a_strong),
        ("Все 8 отношений из ConceptNet", test_all_relations_present),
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
