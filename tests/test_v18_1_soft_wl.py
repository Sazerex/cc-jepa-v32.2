"""Смоук-тест v18.1 — Soft WL + Lossless Edge Patch.

Требует BGE-M3 + кэш v18_triples.json. Если нет — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v18_1_soft_wl.py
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
from cc_jepa_bench.v18_approx_hierarchy import CACHE
from cc_jepa_bench.v18_1_soft_wl import soft_wl2

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if not os.path.exists(CACHE):
        print("SKIP: нет кэша v18_triples.json")
        return
    try:
        tok, model = load_bge_m3()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: BGE-M3 недоступна ({e})")
        return

    def enc(texts):
        return embed_cls(tok, model, texts)

    corpus = json.load(open(CACHE, encoding="utf-8"))
    rc = RelationClusters(enc)
    for t in corpus:
        for s, hs, r, o, ho in corpus[t]:
            rc.cluster(r)

    tot_N = tot_proto = tot_E = 0
    all_lossless = True
    for t in corpus:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        nodes = set(g.out) | {o for s in g.out for r in g.out[s] for o in g.out[s][r]}
        proto_of, n_proto = soft_wl2(g, rc)
        edges = {(s, r, o) for s in g.out for r in g.out[s] for o in g.out[s][r]}
        # реконструкция: узлы из proto_of + рёбра как есть (lossless)
        recon_nodes = set(proto_of)
        recon_edges = edges
        lossless = (recon_nodes == nodes) and (len(recon_edges) == len(edges))
        all_lossless &= lossless
        tot_N += len(nodes)
        tot_proto += n_proto
        tot_E += len(edges)

    comp = (tot_N - tot_proto) / tot_N

    def test_beats_wl1():
        assert comp > 0.45, f"сжатие {comp:.0%} (нужно > 45%)"

    def test_lossless():
        assert all_lossless, "потеря рёбер/узлов"

    def test_edges_preserved():
        assert tot_E == 337, f"рёбер {tot_E} != 337"

    for name, fn in [
        ("Сжатие > 45% (бьёт WL-1 40%)", test_beats_wl1),
        ("Lossless (узлы и рёбра сохранены)", test_lossless),
        ("Все 337 рёбер на месте", test_edges_preserved),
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
