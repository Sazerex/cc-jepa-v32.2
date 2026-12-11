"""Смоук-тест v15.1 — кореференция + открытые отношения.

Требует Qwen3.5-4B + BGE-M3 + сеть. Если недоступно — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15_1.py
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
from cc_jepa_bench.v15_1 import (
    extract_free_from_text, EntityResolver, RelationClusters,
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

    triples = extract_free_from_text(tok_llm, model_llm, text)
    resolver = EntityResolver(enc)
    rel_cluster = RelationClusters(enc)
    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(resolver.resolve(s), rel_cluster.cluster(r), resolver.resolve(o))

    def test_synonyms_merged():
        assert resolver.n_aliases > 0, "алиасы не склеены"

    def test_open_relations():
        assert len(rel_cluster.prototypes) > 12, "отношения не открытые"

    def test_vapor_alias():
        c1 = resolver.resolve("vapor")
        c2 = resolver.resolve("water vapor")
        assert c1 == c2, f"{c1} != {c2}"

    for name, fn in [
        ("Синонимы склеиваются (алиасы > 0)", test_synonyms_merged),
        ("Открытые отношения (> 12 прототипов)", test_open_relations),
        ("vapor и water vapor — один узел", test_vapor_alias),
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
