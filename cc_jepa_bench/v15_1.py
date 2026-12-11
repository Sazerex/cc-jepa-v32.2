"""CC-JEPA v15.1 — кореференция + открытые отношения (без хардкода словарей).

Закрываем две границы v15.0 строго в духе CC-JEPA (никакого хардкода, всё
самоорганизуется через резонанс замороженного базового энкодера):

1. Кореференция/слияние синонимов. Новое понятие сравнивается эмбеддингом с
   существующими каноническими узлами; если косинусное сходство >= tau_syn — это
   алиас канона (аналог D4-схлопывания в L1), а не дубликат узла.
2. Открытые отношения. LLM извлекает СВОБОДНЫЕ предикаты (без фиксированного
   списка); их эмбеддинги кластеризуются в L1-прототипы отношений по косинусу.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_1.py
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import torch

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_llm_teacher import load_teacher, normalize
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.e2e_read3 import fetch_wikipedia

TAU_SYN = 0.87
TAU_REL = 0.80
KEY_ENTITIES = ["water", "ocean", "evaporation", "condensation", "precipitation",
                "vapor", "ice", "heat", "energy", "liquid"]
FACTS_TO_CHECK = [("ocean", "evaporation"), ("evaporation", "heat"),
                  ("condensation", "energy"), ("water", "vapor")]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def rel_key(r):
    return re.sub(r"\s+", "_", r.lower().strip())


# ---------------------------------------------------- свободное извлечение
def free_extract(tok, model, text, max_new=512):
    prompt = (
        "Extract factual triples (subject, relation, object) from the text.\n"
        "The relation is a short natural-language predicate, e.g. \"is a\", "
        "\"lives in\", \"evaporates from\", \"condenses into\", \"contains\", "
        "\"releases\", \"absorbs\".\n"
        "Answer with ONLY a JSON array of {\"s\":..., \"r\":..., \"o\":...}.\n\n"
        f"Text: {text}"
    )
    messages = [{"role": "user", "content": prompt}]
    try:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        chat = tok.apply_chat_template(messages, tokenize=False,
                                       add_generation_prompt=True)
    inputs = tok(chat, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    resp = tok.decode(out[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)

    import json as _json
    m = re.search(r"\[.*\]", resp, re.DOTALL)
    if not m:
        return [], resp
    try:
        triples = _json.loads(m.group(0))
    except _json.JSONDecodeError:
        return [], resp
    out = []
    for t in triples:
        if not (t.get("s") and t.get("o")):
            continue
        s = normalize(t.get("s", ""))
        r = rel_key(t.get("r", ""))
        o = normalize(t.get("o", ""))
        out.append((s, r, o))
    return out, resp


def extract_free_from_text(tok, model, text, chunk_size=4):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    triples = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if not chunk:
            continue
        t, _ = free_extract(tok, model, chunk)
        triples.extend(t)
    return triples


# ---------------------------------------------------- кореференция
class EntityResolver:
    def __init__(self, encode, tau=TAU_SYN):
        self.encode = encode
        self.tau = tau
        self.canonical = []
        self.emb = []
        self.n_aliases = 0

    def resolve(self, name):
        e = self.encode([name])[0]
        if self.canonical:
            sims = [cos(e, ce) for ce in self.emb]
            j = int(np.argmax(sims))
            if sims[j] >= self.tau:
                self.n_aliases += 1
                return self.canonical[j]
        self.canonical.append(name)
        self.emb.append(e)
        return name


# ---------------------------------------------------- кластеризация отношений
class RelationClusters:
    def __init__(self, encode, tau=TAU_REL):
        self.encode = encode
        self.tau = tau
        self.prototypes = []  # (predicate, embedding)

    def cluster(self, rel):
        e = self.encode([rel.replace("_", " ")])[0]
        for i, (p, pe) in enumerate(self.prototypes):
            if cos(e, pe) >= self.tau:
                return i
        self.prototypes.append((rel, e))
        return len(self.prototypes) - 1


def has_edge(g, s, o):
    return o in set(v for rel in g.out.get(s, {}) for v in g.out[s][rel])


def main():
    print("CC-JEPA v15.1 — кореференция + открытые отношения\n")
    text = fetch_wikipedia("Water cycle")
    tok_llm, model_llm = load_teacher()
    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    triples = extract_free_from_text(tok_llm, model_llm, text)
    print(f"  свободных троек извлечено: {len(triples)}")

    resolver = EntityResolver(enc)
    rel_cluster = RelationClusters(enc)
    g = KnowledgeGraph()
    for s, r, o in triples:
        cs = resolver.resolve(s)
        co = resolver.resolve(o)
        cr = rel_cluster.cluster(r)
        g.add(cs, cr, co)

    nodes = set(g.out)
    for s in list(g.out):
        for r in g.out[s]:
            nodes.update(g.out[s][r])
    print(f"  узлов после слияния синонимов: {len(nodes)} "
          f"(v15.0 было 74; склеено алиасов: {resolver.n_aliases})")
    print(f"  L1-прототипов отношений: {len(rel_cluster.prototypes)} "
          f"(v15.0 было 12 захардкоженных)")
    print(f"  рёбер: {g.n_edges}")

    print("\n  прототипы отношений:")
    for i, (p, _) in enumerate(rel_cluster.prototypes):
        print(f"    [{i}] {p}")

    cov = sum(1 for e in KEY_ENTITIES if e in nodes)
    print(f"\n  покрытие понятий: {cov}/10")

    ok = 0
    print("  проверка фактов:")
    for s, o in FACTS_TO_CHECK:
        cs = resolver.resolve(s)
        co = resolver.resolve(o)
        h = has_edge(g, cs, co)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}  "
              f"[канонически {cs} -> {co}]")
    print(f"\n  факты: {ok}/{len(FACTS_TO_CHECK)} (v15.0 было 1/4)")


if __name__ == "__main__":
    main()
