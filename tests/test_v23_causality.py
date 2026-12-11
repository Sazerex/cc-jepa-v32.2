"""Смоук-тест v23 — 3-канальная каузальность + Causal Centrality.

Тест A/B требуют Ollama + сеть (пропускаются, если недоступны).
Тест C (centrality) — чисто графовый, без LLM.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_causality.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v22_advisor import causal_centrality, DEPENDENCIES
from cc_jepa_bench.v19_1_self_learning_parser import prune_dead_ends, WEAK_REQUIRES

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- Тест C: Causal Centrality на демо-графе (без LLM) ---
    def test_centrality_pivotal():
        cent = causal_centrality(DEPENDENCIES)
        # «shelter» (вершина цепочки) — поворотный узел, удаление рвёт предпосылки
        assert cent["shelter"] > 0
        # «wood» — ключевой ресурс (от него зависят shelter/fire/boat)
        assert cent["wood"] >= cent["furnace"]

    def test_prune_abstract():
        # Dead-End Pruning убирает абстрактные тупики, сохраняет базовые ресурсы
        # (clay участвует в нескольких рёбрах -> степень > 1 -> сохраняется)
        triples = [("pottery", "requires", "clay"), ("bricks", "requires", "clay"),
                   ("pottery", "requires", "shrewdness")]
        pruned = prune_dead_ends(triples)
        assert ("pottery", "requires", "shrewdness") not in pruned
        assert ("pottery", "requires", "clay") in pruned

    for name, fn in [
        ("Causal Centrality находит поворотный узел", test_centrality_pivotal),
        ("Dead-End Pruning отсекает абстракции", test_prune_abstract),
    ]:
        check(name, fn)

    # --- Тест A/B: LLM-извлечение (пропуск при недоступном Ollama) ---
    try:
        from cc_jepa_bench.ollama_teacher import ollama_generate
        ollama_generate("OK", num_predict=5)
        ollama_ok = True
    except Exception:
        ollama_ok = False

    if ollama_ok:
        from cc_jepa_bench.text_sources import fetch_gutenberg
        from cc_jepa_bench.ollama_teacher import extract_causality_llm
        txt = fetch_gutenberg(1268)
        pos = txt.lower().find("furnace")
        window = txt[max(0, pos - 2000):pos + 4000]
        triples = extract_causality_llm(window, chunk_size=3, num_predict=400)

        def test_triggers_extracted():
            # 3 канала извлечены (хотя бы triggers на 1-й главе)
            ch1 = fetch_gutenberg(1268)[:4000]
            tb = extract_causality_llm(ch1, chunk_size=3, num_predict=400)
            assert any(c == "triggers" for _, c, _ in tb)

        def test_requires_chain():
            req = [t for t in triples if t[1] == "requires"]
            from collections import defaultdict
            from cc_jepa_bench.v22_advisor import ActiveAdvisor
            deps = defaultdict(set)
            for x, c, y in req:
                deps[x].add(y)
            adv = ActiveAdvisor({k: list(v) for k, v in deps.items()})
            assert any(len(adv.transitive_prereqs(g)) >= 2 for g in deps)

        check("Test B: TRIGGERS извлечены (LLM)", test_triggers_extracted)
        check("Test A: REQUIRES цепочка глубины >= 2 (LLM)", test_requires_chain)
    else:
        print("  (LLM-тесты пропущены: Ollama недоступен)")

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
