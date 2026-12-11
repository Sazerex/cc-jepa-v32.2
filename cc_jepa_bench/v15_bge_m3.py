"""CC-JEPA v15 — сравнение энкодеров на выводе отношения: MiniLM vs BGE-M3.

BGE-M3 (`BAAI/bge-m3`) — сильный мультиязычный энкодер (RU/EN/ZH, 1024-мерный).
Проверяем, поднимает ли он точность вывода отношения, особенно «has»-семейство
(has_a/has_property), на тех же ConceptNet-тройках.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_bge_m3.py
Первый запуск качает BGE-M3 (~2 ГБ).
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_conceptnet import CACHE, build_model, evaluate

BGE_ID = "BAAI/bge-m3"


def load_bge_m3():
    import torch
    from transformers import AutoTokenizer, AutoModel
    print(f"  загрузка {BGE_ID} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(BGE_ID)
    model = AutoModel.from_pretrained(BGE_ID).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return tok, model


def embed_cls(tok, model, texts):
    import torch
    inputs = tok(list(texts), padding=True, truncation=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    return out.last_hidden_state[:, 0].cpu().numpy()


def binary_has(enc):
    collected = json.load(open(CACHE, encoding="utf-8"))
    rng = np.random.RandomState(0)
    X, Y = [], []
    for rel in ("has_a", "has_property"):
        for s, o, _ in collected[rel]:
            X.append(np.concatenate([enc([s])[0], enc([o])[0]]))
            Y.append(rel)
    X = np.stack(X)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    Y = np.array(Y)
    idx = rng.permutation(len(X))
    n = int(len(X) * 0.7)
    tr, te = idx[:n], idx[n:]
    c = 0
    for i in te:
        d = X[tr] @ X[i]
        top = tr[np.argsort(-d)[:9]]
        votes = list(Y[top])
        c += (max(set(votes), key=votes.count) == Y[i])
    return c / len(te)


def main():
    print("CC-JEPA v15 — BGE-M3 vs MiniLM на выводе отношения\n")
    collected = json.load(open(CACHE, encoding="utf-8"))
    tok, model = load_bge_m3()

    def enc(texts):
        return embed_cls(tok, model, texts)

    X, Y, test = build_model(collected, enc)
    acc, per = evaluate(X, Y, test, enc, k=5)
    print(f"\n[(s,o) -> отношение, BGE-M3, k-NN] точность = {acc:.3f} "
          f"(MiniLM: 0.689, шанс 0.125)")
    print("  по отношениям (BGE-M3):")
    for name, a in sorted(per.items(), key=lambda kv: -kv[1]):
        print(f"    {name:14s}: {a:.3f}")

    b = binary_has(enc)
    print(f"\n[has_a vs has_property, BGE-M3] бинарная = {b:.3f} (MiniLM: 0.817)")


if __name__ == "__main__":
    main()
