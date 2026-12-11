"""Смоук-тест v15.3 — head-noun + двунаправленная волна.

Требует Qwen3.5-4B + BGE-M3 + сеть. Если недоступно — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_3.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v15_2 import TopoEntityResolver
from cc_jepa_bench.v15_3 import (
    extract_heads_from_text, reachable_undirected, KEY_ENTITIES, FACTS_TO_CHECK,
)
from cc_jepa_bench.e2e_read3 import fetch_wikipedia

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        tok_llm, model_llm = load_teacher()
        tok_s, model_s = load_bge_m3()
        text = fetch_wikipedia("Water cycle", max_chars=3000)
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: модели/сеть недоступны ({e})")
        return

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    triples = extract_heads_from_text(tok_llm, model_llm, text)
    raw_g = KnowledgeGraph()
    for s, hs, r, o, ho in triples:
        raw_g.add(hs, r, ho)
    resolver = TopoEntityResolver(enc, raw_g)
    rel_cluster = RelationClusters(enc)
    g = KnowledgeGraph()
    for s, hs, r, o, ho in triples:
        cs = resolver.resolve(hs)
        co = resolver.resolve(ho)
        g.add(cs, rel_cluster.cluster(r), co)

    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    cov = sum(1 for e in KEY_ENTITIES if e in nodes)
    ok = sum(1 for s, o in FACTS_TO_CHECK
             if reachable_undirected(g, resolver.resolve(s), resolver.resolve(o)))

    def test_coverage():
        assert cov >= 9, f"покрытие {cov}/10"

    def test_facts():
        assert ok >= 3, f"факты {ok}/4"

    for name, fn in [
        ("Покрытие понятий >= 9/10", test_coverage),
        ("Факты >= 3/4", test_facts),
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
