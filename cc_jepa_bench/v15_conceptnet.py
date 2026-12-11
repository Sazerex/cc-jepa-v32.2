"""CC-JEPA v15 — реальные примеры отношений из ConceptNet (открытый мультиязычный KG).

Ответ на «где взять примеры на отношения»: ConceptNet — свободная база знаний
(миллионы троек «субъект-отношение-объект», EN/RU/ZH). Здесь мы стримим CSV-дамп
с S3, фильтруем по целевым отношениям (EN), и строим прототипы отношений
(смещение в пространстве энкодера) из СОТЕН примеров — вместо 1–4 в игрушечном
учебнике. Затем оцениваем точность вывода отношения (train/test).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_conceptnet.py
Первый запуск качает дамп (стримом, с ранней остановкой) и кэширует подмножество.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_text_graph import load_text_encoder, embed

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data")
CACHE = os.path.join(DATA_DIR, "conceptnet_w2.json")
CSV_URL = "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz"

TARGET_RELS = {
    "/r/IsA": "is_a",
    "/r/HasA": "has_a",
    "/r/PartOf": "part_of",
    "/r/AtLocation": "at_location",
    "/r/UsedFor": "used_for",
    "/r/CapableOf": "capable_of",
    "/r/HasProperty": "has_property",
    "/r/Causes": "causes",
}


def fetch_conceptnet(max_per=400, min_weight=2.0):
    """Стрим CSV-дампа, отфильтровать EN-тройки по весу (консенсус >=2.0).

    Вес >= 2.0 — это подтверждённые несколькими источниками рёбра (меньше шума).
    surfaceText шумный (произвольные предложения), поэтому для модели важнее
    чистота (s,o), а не полный текст.
    """
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            return json.load(f)

    collected = {name: [] for name in TARGET_RELS.values()}
    print(f"  стриминг ConceptNet (surfaceText, {max_per}/отношение) ...", flush=True)
    req = urllib.request.Request(CSV_URL, headers={"User-Agent": "ccjepa/0.1"})
    resp = urllib.request.urlopen(req, timeout=30)
    gz = gzip.GzipFile(fileobj=resp)
    count = 0
    for raw in gz:
        try:
            line = raw.decode("utf-8", "ignore").rstrip("\n")
        except Exception:
            continue
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        rel, start, end = parts[1], parts[2], parts[3]
        if rel not in TARGET_RELS:
            continue
        if not (start.startswith("/c/en/") and end.startswith("/c/en/")):
            continue
        meta = {}
        try:
            meta = json.loads(parts[4])
        except Exception:
            pass
        weight = float(meta.get("weight", 1.0))
        if weight < min_weight:
            continue
        surf = meta.get("surfaceText") or ""
        surf = surf.replace("[[", "").replace("]]", "")
        if not surf:
            continue
        name = TARGET_RELS[rel]
        if len(collected[name]) < max_per:
            collected[name].append([start.split("/")[-1], end.split("/")[-1], surf])
        count += 1
        if count % 300000 == 0:
            print(f"    ... строк обработано {count}, заполнено "
                  f"{sum(len(v) for v in collected.values())}", flush=True)
        if all(len(v) >= max_per for v in collected.values()):
            break
    gz.close()
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(collected, f)
    return collected


def build_model(collected, enc, train_frac=0.75, seed=0):
    """k-NN модель: обучающие конкатенации emb(s)||emb(o) + метки, train/test."""
    rng = np.random.RandomState(seed)
    X, Y = [], []
    test = {}
    for name, triples in collected.items():
        idx = rng.permutation(len(triples))
        n_tr = int(len(triples) * train_frac)
        tr = [triples[i] for i in idx[:n_tr]]
        te = [triples[i] for i in idx[n_tr:]]
        for s, o, _ in tr:
            X.append(np.concatenate([enc(np.array([s]))[0], enc(np.array([o]))[0]]))
            Y.append(name)
        test[name] = te
    X = np.stack(X)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X, np.array(Y), test


def predict(X, Y, emb_s, emb_o, k=5):
    """k-NN по конкатенации: голосование k ближайших обучающих примеров."""
    v = np.concatenate([emb_s, emb_o])
    v = v / (np.linalg.norm(v) + 1e-9)
    d = X @ v
    top = np.argsort(-d)[:k]
    votes = list(Y[top])
    return max(set(votes), key=votes.count)


def evaluate(X, Y, test, enc, k=5):
    """Точность вывода отношения на held-out тройках (по отношениям)."""
    per = {}
    correct = total = 0
    for name, triples in test.items():
        c = 0
        for s, o, _ in triples:
            emb_s = enc(np.array([s]))[0]
            emb_o = enc(np.array([o]))[0]
            c += (predict(X, Y, emb_s, emb_o, k=k) == name)
        per[name] = c / len(triples)
        correct += c
        total += len(triples)
    return correct / total, per


def build_sentence_model(collected, enc, train_frac=0.75, seed=0):
    """k-NN по полному предложению (surfaceText) — классификация отношения."""
    rng = np.random.RandomState(seed)
    X, Y = [], []
    test = {}
    for name, triples in collected.items():
        idx = rng.permutation(len(triples))
        n_tr = int(len(triples) * train_frac)
        tr = [triples[i] for i in idx[:n_tr]]
        te = [triples[i] for i in idx[n_tr:]]
        for _, _, surf in tr:
            X.append(enc(np.array([surf]))[0])
            Y.append(name)
        test[name] = [t[2] for t in te]
    X = np.stack(X)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    return X, np.array(Y), test


def evaluate_sentence(X, Y, test, enc, k=5):
    per = {}
    correct = total = 0
    for name, sentences in test.items():
        c = 0
        for surf in sentences:
            v = enc(np.array([surf]))[0]
            v = v / (np.linalg.norm(v) + 1e-9)
            top = np.argsort(-(X @ v))[:k]
            votes = list(Y[top])
            c += (max(set(votes), key=votes.count) == name)
        per[name] = c / len(sentences)
        correct += c
        total += len(sentences)
    return correct / total, per


def main():
    print("CC-JEPA v15 — реальные примеры отношений из ConceptNet\n")
    collected = fetch_conceptnet()
    print(f"  получено троек по отношениям:")
    for name, triples in collected.items():
        print(f"    {name:14s}: {len(triples)}")

    tok, model = load_text_encoder()

    def enc(texts):
        return embed(tok, model, list(texts))

    proto = None
    # (s, o) -> отношение (link prediction)
    X, Y, test = build_model(collected, enc)
    acc_so, per_so = evaluate(X, Y, test, enc, k=5)
    print(f"\n[(s,o) -> отношение, k-NN] точность = {acc_so:.3f} "
          f"(шанс 1/{len(collected)} = {1/len(collected):.3f})")
    print("  по отношениям:")
    for name, a in sorted(per_so.items(), key=lambda kv: -kv[1]):
        print(f"    {name:14s}: {a:.3f}")

    # предложение -> отношение (реальная задача «чтения»)
    Xs, Ys, tests = build_sentence_model(collected, enc)
    acc_sent, per_sent = evaluate_sentence(Xs, Ys, tests, enc, k=5)
    print(f"\n[предложение -> отношение, k-NN] точность = {acc_sent:.3f}")
    print("  по отношениям:")
    for name, a in sorted(per_sent.items(), key=lambda kv: -kv[1]):
        print(f"    {name:14s}: {a:.3f}")


if __name__ == "__main__":
    main()
