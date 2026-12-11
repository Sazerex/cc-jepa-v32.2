"""CC-JEPA — сквозной пайплайн на реальном корпусе (Ollama Qwen3.8-27B экстрактор).

Полный цикл: реальные статьи -> LLM-экстрактор (27B, Ollama) -> граф CC-JEPA
(кореференция + открытые отношения + head-linking) -> multi-hop факт-чек.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\e2e_pipeline.py
Требует Ollama (qwen3.8-27b) и BGE-M3.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v15_2 import TopoEntityResolver
from cc_jepa_bench.v15_3 import reachable_undirected
from cc_jepa_bench.ollama_teacher import extract_heads_from_text_ollama, normalize

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")
CACHE = os.path.join(DATA_DIR, "e2e_ollama_triples.json")

ARTICLES = ["Water cycle", "Carbon cycle", "Nitrogen cycle", "Photosynthesis",
            "Evaporation", "Condensation", "Plate tectonics", "Ocean current"]

FACTS = [
    ("water", "evaporation"), ("ocean", "evaporation"), ("water", "vapor"),
    ("evaporation", "heat"), ("condensation", "energy"), ("plant", "sunlight"),
]


def fetch_article(title, max_chars=2000):
    url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
           f"&explaintext=1&titles={urllib.request.quote(title)}&format=json")
    req = urllib.request.Request(url, headers={"User-Agent": "ccjepa/0.1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.load(r)
    return list(d["query"]["pages"].values())[0]["extract"][:max_chars]


def build_corpus():
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)
    corpus = {}
    for t in ARTICLES:
        print(f"  извлечение (Ollama 27B): {t}", flush=True)
        text = fetch_article(t)
        corpus[t] = extract_heads_from_text_ollama(text)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(corpus, f)
    return corpus


def main():
    print("CC-JEPA — сквозной пайплайн на реальном корпусе (Ollama 27B)\n")
    corpus = build_corpus()

    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    rel_cluster = RelationClusters(enc)
    all_triples = []
    for t in corpus:
        all_triples.extend(corpus[t])
    for s, hs, r, o, ho in all_triples:
        rel_cluster.cluster(r)

    raw_g = KnowledgeGraph()
    for s, hs, r, o, ho in all_triples:
        raw_g.add(hs, r, ho)
    resolver = TopoEntityResolver(enc, raw_g)

    g = KnowledgeGraph()
    for s, hs, r, o, ho in all_triples:
        cs = resolver.resolve(hs)
        co = resolver.resolve(ho)
        g.add(cs, rel_cluster.cluster(r), co)
        if s != hs:
            g.add(normalize(s), "instance_of", cs)
        if o != ho:
            g.add(normalize(o), "instance_of", co)

    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])

    print(f"\n  троек: {len(all_triples)}, узлов: {len(nodes)}, "
          f"рёбер: {g.n_edges}, L1-отношений: {len(rel_cluster.prototypes)}, "
          f"алиасов: {resolver.n_aliases}")

    ok = 0
    print("\n  факт-чек (двунаправленная волна):")
    for s, o in FACTS:
        cs = resolver.resolve(s)
        co = resolver.resolve(o)
        h = reachable_undirected(g, cs, co, max_depth=3)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}")
    print(f"\n  факты: {ok}/{len(FACTS)}")


if __name__ == "__main__":
    main()
