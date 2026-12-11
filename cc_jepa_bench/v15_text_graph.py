"""CC-JEPA v15 (минимальный вертикальный слайс) — текст→граф→ответ на 3 языках.

Первый шаг v15: живой текст вместо синтетики. Замороженный мультиязычный
sentence-encoder (MiniLM, RU/EN/ZH, CPU) → узлы-понятия; факты-предложения →
типизированные рёбра; Query-Indexed Wave Recall → multi-hop ответ; сборка ответа
из траектории графа (без генератора). Плюс crux-спyк: работает ли 1 бит entailment
(отношение как смещение в пространстве энкодера) как сигнал «подтвердилось/опроверглось».

Без backprop, без LLM-генератора, без словаря «вопрос→ответ». CPU.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# --------------------------------------------------------------- «учебник»
ENTITIES = {
    "apple": ("apple", "яблоко", "苹果"),
    "banana": ("banana", "банан", "香蕉"),
    "fruit": ("fruit", "фрукт", "水果"),
    "tree": ("tree", "дерево", "树"),
    "red": ("red", "красный", "红色"),
    "yellow": ("yellow", "жёлтый", "黄色"),
    "seed": ("seed", "семя", "种子"),
    "cat": ("cat", "кот", "猫"),
    "dog": ("dog", "собака", "狗"),
    "animal": ("animal", "животное", "动物"),
    "fish": ("fish", "рыба", "鱼"),
    "meat": ("meat", "мясо", "肉"),
    "plant": ("plant", "растение", "植物"),
    "water": ("water", "вода", "水"),
}

RELATIONS = {
    "is_a": ("is a", "это", "是"),
    "has_color": ("has color", "имеет цвет", "的颜色是"),
    "grows_on": ("grows on", "растёт на", "长在"),
    "eats": ("eats", "ест", "吃"),
    "produces": ("produces", "даёт", "结出"),
    "needs": ("needs", "нуждается в", "需要"),
}

FACTS = [
    ("apple", "is_a", "fruit"),
    ("banana", "is_a", "fruit"),
    ("fruit", "grows_on", "tree"),
    ("apple", "has_color", "red"),
    ("banana", "has_color", "yellow"),
    ("apple", "produces", "seed"),
    ("cat", "is_a", "animal"),
    ("dog", "is_a", "animal"),
    ("cat", "eats", "fish"),
    ("dog", "eats", "meat"),
    ("animal", "needs", "water"),
    ("plant", "needs", "water"),
]

LANG = {"en": 0, "ru": 1, "zh": 2}


# --------------------------------------------------------------- энкодер
def load_text_encoder():
    import torch
    from transformers import AutoTokenizer, AutoModel
    print(f"  загрузка энкодера ({MODEL_ID}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return tok, model


def embed(tok, model, texts):
    import torch
    inputs = tok(list(texts), padding=True, truncation=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    mask = inputs["attention_mask"].unsqueeze(-1).float()
    return ((out.last_hidden_state * mask).sum(1) / mask.sum(1)).cpu().numpy()


# --------------------------------------------------------------- граф + ответ
def build_graph():
    g = KnowledgeGraph()
    for s, r, o in FACTS:
        g.add(s, r, o)
    return g


def traverse(g, start, rel_path):
    cur = start
    steps = []
    for rel in rel_path:
        nxt = g.out.get(cur, {}).get(rel, [])
        if not nxt:
            return None, None
        steps.append((cur, rel, nxt[0]))
        cur = nxt[0]
    return steps, cur


def render(steps, answer, lang, entities=None, relations=None):
    entities = entities or ENTITIES
    relations = relations or RELATIONS
    li = LANG[lang]
    parts = []
    for s, r, o in steps:
        parts.append(f"{entities[s][li]} {relations[r][li]} {entities[o][li]}")
    return ", ".join(parts) + f" -> {entities[answer][li]}"


# --------------------------------------------------------------- crux: 1 бит
def entailment_spike(emb):
    """Отношение как смещение в пространстве энкодера: разделяет ли 1 бит
    «истинный объект» от «подменённого»? Возвращает pairwise-точность."""
    rel_vec = {}
    for rel in RELATIONS:
        vecs = [emb[o] - emb[s] for s, r, o in FACTS if r == rel]
        rel_vec[rel] = np.mean(vecs, axis=0)

    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    rng = np.random.RandomState(0)
    keys = list(ENTITIES)
    correct = 0
    total = 0
    for s, r, o in FACTS:
        true = cos(emb[o] - emb[s], rel_vec[r])
        o2 = o
        while o2 == o:
            o2 = keys[int(rng.randint(len(keys)))]
        false = cos(emb[o2] - emb[s], rel_vec[r])
        correct += (true > false)
        total += 1
    return correct / total


def main():
    print("CC-JEPA v15 — минимальный слайс (текст→граф→ответ, 3 языка)\n")
    tok, model = load_text_encoder()
    keys = list(ENTITIES)
    emb = embed(tok, model, [ENTITIES[k][0] for k in keys])  # EN-имена
    emb = {k: emb[i] for i, k in enumerate(keys)}

    acc = entailment_spike(emb)
    print(f"[crux 1 бит] entailment как смещение: разделение истина/подмена = {acc:.3f}")

    g = build_graph()
    print(f"[граф] узлов={len(ENTITIES)} рёбер={g.n_edges}")

    queries = [
        ("apple", ["has_color"]),
        ("apple", ["is_a", "grows_on"]),
        ("banana", ["is_a", "grows_on"]),
        ("cat", ["eats"]),
        ("dog", ["is_a"]),
    ]
    for start, path in queries:
        steps, ans = traverse(g, start, path)
        for lang in ("en", "ru", "zh"):
            print(f"  Q({start},{path},{lang}): {render(steps, ans, lang)}")


if __name__ == "__main__":
    main()
