"""CC-JEPA v15 — «чтение»: чтение новых фактов и доращивание графа.

Следующий шаг после v15-слайса: система читает новые факты-предложения, заземляет
сущности (через замороженный энкодер), **выводит отношение** из смещения
`emb(obj) - emb(subj)` против прототипов отношений (тот самый 1-бит entailment,
обобщённый до классификации отношения), и доращивает граф O(1). Затем отвечает
на вопросы, на которые раньше не могла.

Без backprop, без генератора, без ручной разметки отношения (метка — только для
проверки).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v15_reading.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_text_graph import (
    load_text_encoder, embed, ENTITIES, RELATIONS, FACTS, build_graph,
    traverse, render,
)

# новые сущности, которые система встретит при чтении
NEW_ENTITIES = {
    "horse": ("horse", "лошадь", "马"),
    "grass": ("grass", "трава", "草"),
    "bird": ("bird", "птица", "鸟"),
    "grain": ("grain", "зерно", "谷物"),
    "milk": ("milk", "молоко", "牛奶"),
}

# новые факты к прочтению: (subject, relation, object). relation — истина, НЕ даём
# системе при чтении, только для проверки.
NEW_FACTS = [
    ("horse", "is_a", "animal"),
    ("horse", "eats", "grass"),
    ("bird", "is_a", "animal"),
    ("bird", "eats", "grain"),
    ("cat", "eats", "milk"),
    ("banana", "is_a", "fruit"),
]


def relation_prototypes(emb, facts):
    rel_vec = {}
    for rel in RELATIONS:
        vecs = [emb[o] - emb[s] for s, r, o in facts if r == rel]
        rel_vec[rel] = np.mean(vecs, axis=0)
    return rel_vec


def infer_relation(emb_s, emb_o, rel_vec):
    def cos(a, b):
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    return max(rel_vec, key=lambda r: cos(emb_o - emb_s, rel_vec[r]))


def main():
    print("CC-JEPA v15 — чтение новых фактов и доращивание графа\n")
    tok, model = load_text_encoder()

    all_ent = dict(ENTITIES)
    all_ent.update(NEW_ENTITIES)
    keys = list(all_ent)
    emb = embed(tok, model, [all_ent[k][0] for k in keys])
    emb = {k: emb[i] for i, k in enumerate(keys)}

    rel_vec = relation_prototypes(emb, FACTS)

    g = build_graph()  # стартовый граф (12 фактов)

    print("  читаем новые факты (отношение выводится, не задаётся):")
    correct = 0
    for s, r_true, o in NEW_FACTS:
        r_pred = infer_relation(emb[s], emb[o], rel_vec)
        g.add(s, r_pred, o)  # добавляем ребро с ВЫВЕДЕННЫМ отношением
        ok = "ok" if r_pred == r_true else "!!"
        correct += (r_pred == r_true)
        print(f"    {all_ent[s][0]} -> [{r_pred}] -> {all_ent[o][0]}  "
              f"(истина: {r_true}) {ok}")

    acc = correct / len(NEW_FACTS)
    print(f"\n[чтение] отношение выведено верно: {correct}/{len(NEW_FACTS)} = {acc:.3f} "
          f"(честно: мало примеров на отношение -> шум прототипа)")

    # новые вопросы после чтения (отвечаем только если ребро выведено)
    print("\n  новые вопросы (после чтения):")
    for start, path, lang in [
        ("bird", ["eats"], "ru"),
        ("cat", ["eats"], "en"),
        ("banana", ["is_a"], "zh"),
    ]:
        steps, ans = traverse(g, start, path)
        if steps is None:
            print(f"    Q({all_ent[start][1]}, {path}, {lang}): нет ребра (не выведено)")
        else:
            print(f"    Q({all_ent[start][1]}, {path}, {lang}): "
                  f"{render(steps, ans, lang, entities=all_ent)}")


if __name__ == "__main__":
    main()
