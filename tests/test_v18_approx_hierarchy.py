"""Смоук-тест v18.0 — приближённая факторизация (роль vs WL).

Требует BGE-M3 + кэш v18_triples.json. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v18_approx_hierarchy.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v18_approx_hierarchy import CACHE, role_signature

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if not os.path.exists(CACHE):
        print("SKIP: нет кэша v18_triples.json (запустите v18_approx_hierarchy.py)")
        return
    try:
        tok_s, model_s = load_bge_m3()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: BGE-M3 недоступна ({e})")
        return

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    corpus = json.load(open(CACHE, encoding="utf-8"))
    rel_cluster = RelationClusters(enc)
    for t in corpus:
        for s, hs, r, o, ho in corpus[t]:
            rel_cluster.cluster(r)

    all_roles = set()
    n_entities = 0
    for t in corpus:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        nodes = set(g.out)
        for s in list(g.out):
            for r in g.out[s]:
                nodes.update(g.out[s][r])
        n_entities += len(nodes)
        for n in nodes:
            all_roles.add(role_signature(g, n, rel_cluster))

    comp = n_entities / max(len(all_roles), 1)

    def test_roles_fewer_than_entities():
        assert len(all_roles) < n_entities, f"ролей {len(all_roles)} >= сущностей {n_entities}"

    def test_compression_positive():
        assert comp > 1.0, f"сжатие {comp:.2f}"

    for name, fn in [
        ("Ролей меньше, чем сущностей", test_roles_fewer_than_entities),
        ("Сжатие > 1x", test_compression_positive),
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
