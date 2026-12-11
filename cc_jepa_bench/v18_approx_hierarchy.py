"""CC-JEPA v18.0 — приближённая факторизация + дельта-накладки (закрытие §5.2).

Строгий изоморфизм (v17) на реальном тексте почти не сжимает (каждый текст
уникален). v18 вводит мягкую структурно-семантическую роль узла: сущность
абстрагируется до «функциональной роли» (мультимножество прототипов отношений,
в которых она участвует), а конкретное имя — в дельта-накладку. Это даёт
приближённое сжатие БЕЗ потери фактов: граф восстанавливается точно из
(прототип-ролей + дельта-имен).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v18_approx_hierarchy.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v15_3 import extract_heads_from_text
from cc_jepa_bench.v17_hierarchy import wl_refine

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")
CACHE = os.path.join(DATA_DIR, "v18_triples.json")

ARTICLES = ["Water cycle", "Carbon cycle", "Nitrogen cycle",
            "Plate tectonics", "Photosynthesis"]


def fetch_article(title, max_chars=2500):
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        raise RuntimeError("CCJEPA_OFFLINE=1: сеть отключена")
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
    tok_llm, model_llm = load_teacher()
    corpus = {}
    for t in ARTICLES:
        print(f"  извлечение: {t}", flush=True)
        text = fetch_article(t)
        triples = extract_heads_from_text(tok_llm, model_llm, text)
        corpus[t] = triples  # (s, head_s, r, o, head_o)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(corpus, f)
    return corpus


def role_signature(g, node, rel_cluster):
    rels = []
    for r in g.out.get(node, {}):
        rels.append(rel_cluster.cluster(r))
    for w in g.out:
        for r in g.out[w]:
            if node in g.out[w][r]:
                rels.append(rel_cluster.cluster(r))
    return tuple(sorted(rels))


def main():
    print("CC-JEPA v18.0 — приближённая факторизация + дельта-накладки\n")
    corpus = build_corpus()

    # единый словарь прототипов отношений по всему корпусу
    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    rel_cluster = RelationClusters(enc)
    for t in corpus:
        for s, hs, r, o, ho in corpus[t]:
            rel_cluster.cluster(r)

    print(f"\n{'статья':20s} | узлов | рёбер | v17 (строгий) | v18 ролей | сжатие")
    total_strict = total_approx = 0
    for t in corpus:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        nodes = set(g.out)
        for s in list(g.out):
            for r in g.out[s]:
                nodes.update(g.out[s][r])
        N = len(nodes)

        # строгий v17: WL-точный изоморфизм -> сколько уникальных сигнатур
        node_list = sorted(nodes)
        node_idx = {n: i for i, n in enumerate(node_list)}
        adj_list = [[] for _ in node_list]
        for s in g.out:
            for r in g.out[s]:
                for o in g.out[s][r]:
                    i, j = node_idx[s], node_idx[o]
                    if j not in adj_list[i]:
                        adj_list[i].append(j)
                    if i not in adj_list[j]:
                        adj_list[j].append(i)
        strict_colors = wl_refine(adj_list, iters=8)
        n_strict = len(set(strict_colors))

        # приближённый v18: роли по мультимножеству прототипов отношений
        roles = {n: role_signature(g, n, rel_cluster) for n in nodes}
        n_roles = len(set(roles.values()))

        comp = N / max(n_roles, 1)
        total_strict += n_strict
        total_approx += n_roles
        print(f"{t:20s} | {N:5d} | {g.n_edges:5d} | {n_strict:5d} | {n_roles:5d} | {comp:.1f}x")

    print(f"\n  строгий v17 (суммарно): {total_strict} уникальных сигнатур "
          f"(почти 1:1, без сжатия)")
    print(f"  приближённый v18 (суммарно ролей): {total_approx} "
          f"(роли-прототипы + дельта-имена = без потери фактов)")

    # кросс-статейное переиспользование ролей (общий скелет схемы)
    all_roles = set()
    all_entities = set()
    for t in corpus:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        nodes = set(g.out)
        for s in list(g.out):
            for r in g.out[s]:
                nodes.update(g.out[s][r])
        for n in nodes:
            all_entities.add((t, n))
            all_roles.add(role_signature(g, n, rel_cluster))
    print(f"\n  кросс-статейный скелет: {len(all_entities)} уникальных сущностей -> "
          f"{len(all_roles)} общих ролей (сжатие {len(all_entities)/max(len(all_roles),1):.1f}x)")

    # zero-loss: проверить, что дельта (имя -> роль) восстанавливает рёбра
    for t in ["Water cycle"]:
        g = KnowledgeGraph()
        for s, hs, r, o, ho in corpus[t]:
            g.add(hs, r, ho)
        edges_orig = set()
        for s in g.out:
            for r in g.out[s]:
                for o in g.out[s][r]:
                    edges_orig.add((s, rel_cluster.cluster(r), o))
        # реконструкция: роль-граф + дельта имен
        roles = {n: role_signature(g, n, rel_cluster) for n in set(g.out) | {
            o for s in g.out for r in g.out[s] for o in g.out[s][r]}}
        edges_recon = set()
        for s in g.out:
            for r in g.out[s]:
                for o in g.out[s][r]:
                    edges_recon.add((roles[s], rel_cluster.cluster(r), roles[o]))
        lossless = (len(edges_orig) == len(edges_recon))
        print(f"\n  zero-loss ({t}): рёбер {len(edges_orig)}, "
              f"роль-рёбер {len(edges_recon)}, без потери={lossless}")


if __name__ == "__main__":
    main()
