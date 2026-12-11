"""CC-JEPA v15.3 — синтаксический head-noun + двунаправленная волна.

Три системных фикса для проверки фактов на реальном тексте:
1. Head Noun Extraction: LLM при извлечении выдаёт для каждой сущности её
   синтаксическую вершину (head) — без косинусного порога 0.80 по BGE-M3.
   Полная фраза связывается с ядром ребром instance_of.
2. Undirected Wave Traversal: поиск связи идёт по рёбрам в ОБЕ стороны
   (причина/следствие в тексте часто записаны в обратном порядке).
3. Топологический фильтр кореференции (из v15.2) сохраняется.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_3.py
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, normalize
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters, rel_key
from cc_jepa_bench.v15_2 import TopoEntityResolver
from cc_jepa_bench.e2e_read3 import fetch_wikipedia

KEY_ENTITIES = ["water", "ocean", "evaporation", "condensation", "precipitation",
                "vapor", "ice", "heat", "energy", "liquid"]
FACTS_TO_CHECK = [("ocean", "evaporation"), ("evaporation", "heat"),
                  ("condensation", "energy"), ("water", "vapor")]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def extract_heads(tok, model, text, max_new=512):
    prompt = (
        "Extract factual triples from the text. For each subject and object, also "
        "give its head concept: the single main noun/word it refers to "
        "(e.g. \"86% of global evaporation\" -> \"evaporation\", \"latent heat\" -> \"heat\", "
        "\"condensation phase\" -> \"condensation\").\n"
        "Answer with ONLY a JSON array of {\"s\":..., \"head_s\":..., \"r\":..., "
        "\"o\":..., \"head_o\":...}.\n\n"
        f"Text: {text}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
    import torch
    import json as _json
    inputs = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    resp = tok.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    m = re.search(r"\[.*\]", resp, re.DOTALL)
    if not m:
        return [], resp
    try:
        triples = _json.loads(m.group(0))
    except _json.JSONDecodeError:
        return [], resp
    out = []
    for t in triples:
        s = normalize(t.get("s", ""))
        hs = normalize(t.get("head_s", "") or t.get("s", ""))
        r = rel_key(t.get("r", ""))
        o = normalize(t.get("o", ""))
        ho = normalize(t.get("head_o", "") or t.get("o", ""))
        if s and o:
            out.append((s, hs, r, o, ho))
    return out, resp


def extract_heads_from_text(tok, model, text, chunk_size=2):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    triples = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if not chunk:
            continue
        t, _ = extract_heads(tok, model, chunk, max_new=1024)
        triples.extend(t)
    return triples


def reachable_undirected(g, start, target, max_depth=3):
    """Двунаправленная волна: рёбра проходятся в обе стороны."""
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
            for w, rels in g.out.items():
                if u in set(v for r in rels for v in rels[r]):
                    if w == target:
                        return True
                    if w not in seen:
                        seen.add(w)
                        nxt.add(w)
        frontier = nxt
        if not frontier:
            break
    return False


def main():
    print("CC-JEPA v15.3 — head-noun + двунаправленная волна\n")
    text = fetch_wikipedia("Water cycle")
    tok_llm, model_llm = load_teacher()
    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    triples = extract_heads_from_text(tok_llm, model_llm, text)
    print(f"  троек с head-ами: {len(triples)}")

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
        if s != hs:
            g.add(normalize(s), "instance_of", cs)
        if o != ho:
            g.add(normalize(o), "instance_of", co)

    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    print(f"  узлов: {len(nodes)}, алиасов: {resolver.n_aliases}, "
          f"L1-отношений: {len(rel_cluster.prototypes)}")

    cov = sum(1 for e in KEY_ENTITIES if e in nodes)
    print(f"  покрытие понятий: {cov}/{len(KEY_ENTITIES)}")

    print("\n  проверка фактов (двунаправленная волна <=3):")
    ok = 0
    for s, o in FACTS_TO_CHECK:
        cs = resolver.resolve(s)
        co = resolver.resolve(o)
        h = reachable_undirected(g, cs, co, max_depth=3)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}")
    print(f"\n  факты: {ok}/{len(FACTS_TO_CHECK)} (v15.0–v15.2 было 0–1/4)")


if __name__ == "__main__":
    main()
