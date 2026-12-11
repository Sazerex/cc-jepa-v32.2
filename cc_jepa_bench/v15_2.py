"""CC-JEPA v15.2 — топологический фильтр кореференции + head-concept linking.

Закрываем две причины v15.1 (пере-склейка родственных понятий и отрыв составных
фраз от ядерных сущностей) строго через принципы CC-JEPA:

1. Топологический фильтр. Слияние узлов разрешено, только если: (а) косинус
   эмбеддингов >= 0.88, И (б) узлы НЕ связаны напрямую в сыром графе (запрет
   самозамкнутых петель: water и water cycle связаны ребром -> не склеивать).
2. Head-concept linking. Составная фраза («86% of global evaporation», «latent
   heat») получает ребро instance_of к своему ядерному понятию (evaporation,
   heat), поэтому волна проходит цепочку за 2-3 шага.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_2.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, normalize
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import extract_free_from_text, RelationClusters, rel_key
from cc_jepa_bench.e2e_read3 import fetch_wikipedia

TAU_SYN = 0.88
KEY_ENTITIES = ["water", "ocean", "evaporation", "condensation", "precipitation",
                "vapor", "ice", "heat", "energy", "liquid"]
FACTS_TO_CHECK = [("ocean", "evaporation"), ("evaporation", "heat"),
                  ("condensation", "energy"), ("water", "vapor")]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class TopoEntityResolver:
    def __init__(self, encode, raw_graph, tau=TAU_SYN):
        self.encode = encode
        self.raw_graph = raw_graph
        self.tau = tau
        self.canonical = []
        self.emb = []
        self.n_aliases = 0

    def _topo_ok(self, name, cand):
        """Запрет слияния, если name и cand связаны напрямую (самопетля)."""
        out_n = {v for rel in self.raw_graph.out.get(name, {})
                 for v in self.raw_graph.out[name][rel]}
        out_c = {v for rel in self.raw_graph.out.get(cand, {})
                 for v in self.raw_graph.out[cand][rel]}
        return cand not in out_n and name not in out_c

    def resolve(self, name):
        e = self.encode([name])[0]
        if self.canonical:
            order = sorted(range(len(self.canonical)),
                           key=lambda j: -cos(e, self.emb[j]))
            for j in order:
                if cos(e, self.emb[j]) >= self.tau and self._topo_ok(name, self.canonical[j]):
                    self.n_aliases += 1
                    return self.canonical[j]
        self.canonical.append(name)
        self.emb.append(e)
        return name


def reachable(g, start, target, max_depth=3):
    """Многошаговая волна: есть ли путь start -> target глубиной <= max_depth."""
    if start == target:
        return True
    frontier, seen = {start}, {start}
    for _ in range(max_depth):
        nxt = set()
        for u in frontier:
            for rel in g.out.get(u, {}):
                for v in g.out[u][rel]:
                    if v == target:
                        return True
                    if v not in seen:
                        seen.add(v)
                        nxt.add(v)
        frontier = nxt
        if not frontier:
            break
    return False


def main():
    print("CC-JEPA v15.2 — топологический фильтр + head-concept linking\n")
    text = fetch_wikipedia("Water cycle")
    tok_llm, model_llm = load_teacher()
    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    triples = extract_free_from_text(tok_llm, model_llm, text)
    print(f"  свободных троек: {len(triples)}")

    # сырой граф (для топологического фильтра)
    raw_g = KnowledgeGraph()
    for s, r, o in triples:
        raw_g.add(s, r, o)

    # кореференция с топологическим фильтром
    resolver = TopoEntityResolver(enc, raw_g)
    all_ent = set()
    for s, r, o in triples:
        all_ent.add(s)
        all_ent.add(o)
    mapping = {e: resolver.resolve(e) for e in sorted(all_ent)}

    rel_cluster = RelationClusters(enc)
    g = KnowledgeGraph()
    for s, r, o in triples:
        g.add(mapping[s], rel_cluster.cluster(r), mapping[o])

    # head-concept linking: составная фраза -> ядерное понятие (instance_of).
    # Ядерное слово = слово, чей эмбеддинг ближе всего к эмбеддингу фразы
    # (составное), а не «грамматическая голова» (для «condensation phase» это
    # «condensation», не «phase»). Без словаря — чистый резонанс эмбеддингов.
    n_head_links = 0
    for phrase in sorted(all_ent):
        if " " not in phrase:
            continue
        pe = enc([phrase])[0]
        words = [normalize(w) for w in phrase.split()
                 if len(normalize(w)) > 2 and not any(c.isdigit() for c in normalize(w))]
        best_w, best_s = None, -1.0
        for w in words:
            s = cos(pe, enc([w])[0])
            if s > best_s:
                best_s, best_w = s, w
        if best_w and best_s >= 0.80:
            head_canon = resolver.resolve(best_w)
            if head_canon != mapping[phrase]:
                g.add(mapping[phrase], "instance_of", head_canon)
                n_head_links += 1

    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    print(f"  узлов: {len(nodes)} (v15.1 было 95), алиасов: {resolver.n_aliases} "
          f"(v15.1 было 75), head-линков: {n_head_links}")
    print(f"  L1-прототипов отношений: {len(rel_cluster.prototypes)}")

    cov = sum(1 for e in KEY_ENTITIES if e in nodes)
    print(f"  покрытие понятий: {cov}/{len(KEY_ENTITIES)}")

    print("\n  проверка фактов (многошаговая волна <=3):")
    ok = 0
    for s, o in FACTS_TO_CHECK:
        cs = mapping.get(s, s)
        co = mapping.get(o, o)
        h = reachable(g, cs, co, max_depth=3)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}")
    print(f"\n  факты: {ok}/{len(FACTS_TO_CHECK)} (v15.0/v15.1 было 1/4)")


if __name__ == "__main__":
    main()
