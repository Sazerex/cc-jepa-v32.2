"""CC-JEPA — Сенсомоторное заземление (действие -> последствие).

Самая глубокая ступень заземления (мастер-план §5): слово = узел, заземлённый не
в картинку и не в звук, а в **последствия действий**. Смысл «мяч» = «если толкнуть —
укатится, если уронить — отскочит», а не «красный круг» (ответ на Chinese Room).

Механизм тот же, что в навигации (1 бит action_succeeded): понятие = вектор
аффордансов (отклик на набор действий) -> кластеризация -> поведенческий прототип
-> слово. Понимание = предсказание исхода НЕнаблюдавшегося действия.

Без backprop, CPU.
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v11_5_grounded import kmeans, nearest

ACTIONS = ["push", "drop", "squeeze", "throw", "heat", "wet"]

FAMILIES = {
    "rigid":    [0.1, 0.1, 0.0, 0.2, 0.2, 0.1],
    "elastic":  [0.8, 0.9, 0.7, 0.9, 0.2, 0.1],
    "fragile":  [0.3, 1.0, 0.4, 0.8, 0.3, 0.1],
    "reactive": [0.2, 0.2, 0.1, 0.3, 0.9, 0.9],
}

OBJECTS = [
    ("rigid", "stone", "камень", "石头"),
    ("rigid", "table", "стол", "桌子"),
    ("elastic", "ball", "мяч", "球"),
    ("elastic", "balloon", "шарик", "气球"),
    ("fragile", "glass", "стекло", "玻璃"),
    ("fragile", "egg", "яйцо", "鸡蛋"),
    ("reactive", "ice", "лёд", "冰"),
    ("reactive", "salt", "соль", "盐"),
]

N_OBSERVED = 3  # сколько действий наблюдаем, остальные предсказываем


def generate(n_per=8, seed=0, noise=0.04):
    rng = np.random.RandomState(seed)
    vecs = []
    for fam, en, ru, zh in OBJECTS:
        for _ in range(n_per):
            vecs.append(np.array(FAMILIES[fam], dtype=np.float32)
                        + rng.normal(0, noise, 6).astype(np.float32))
    return np.stack(vecs)


def make_test(n_per=8, seed=1000, noise=0.04):
    rng = np.random.RandomState(seed)
    vecs = []
    for fam, en, ru, zh in OBJECTS:
        for _ in range(n_per):
            vecs.append(np.array(FAMILIES[fam], dtype=np.float32)
                        + rng.normal(0, noise, 6).astype(np.float32))
    return np.stack(vecs)


def run(seed=0):
    train = generate(8, seed=seed)
    cent = kmeans(train, k=4, rng=np.random.RandomState(seed))
    cl = nearest(cent, train)

    # заземление: слово -> доминирующий прототип объекта
    word_proto = {l: {} for l in range(3)}
    proto_word = {l: {} for l in range(3)}
    for i, (fam, en, ru, zh) in enumerate(OBJECTS):
        lo, hi = i * 8, (i + 1) * 8
        proto = int(np.bincount(cl[lo:hi]).argmax())
        for lang, w in enumerate((en, ru, zh)):
            word_proto[lang][w] = proto
            proto_word[lang][proto] = w

    # чистота (train): каждый прототип -> одно семейство
    fam_of = {i: OBJECTS[i][0] for i in range(len(OBJECTS))}
    purity = 0.0
    for proto in range(4):
        idx = np.where(cl == proto)[0]
        fams = [fam_of[i // 8] for i in idx]
        dom = max(fams.count(f) for f in set(fams))
        purity += dom
    purity /= len(train)

    # предсказание исхода ненаблюдавшихся действий
    test = make_test(8, seed=1000 + seed)
    obs = [0, 1, 4]  # наблюдаем push, drop, heat
    hid = [2, 3, 5]  # предсказываем squeeze, throw, wet
    mae = 0.0
    fam_acc = 0
    for i in range(len(test)):
        v = test[i]
        d = ((cent[:, obs] - v[obs]) ** 2).sum(axis=1)
        proto = int(np.argmin(d))
        mae += np.abs(cent[proto][hid] - v[hid]).mean()
        fam_acc += (proto == int(np.bincount(cl[i // 8 * 8:(i // 8 + 1) * 8]).argmax()))
    mae /= len(test)
    fam_acc /= len(test)

    # O(1) добавление нового понятия
    t0 = time.perf_counter()
    new_vec = np.array(FAMILIES["elastic"], dtype=np.float32) + \
        np.random.RandomState(0).normal(0, 0.04, 6).astype(np.float32)
    new_cent = np.concatenate([cent, new_vec[None, :]])  # append
    add_us = (time.perf_counter() - t0) * 1e6

    return {
        "n_objects": len(OBJECTS), "n_protos": 4,
        "purity": purity, "pred_mae": mae, "pred_fam_acc": fam_acc,
        "add_us": add_us, "compression": len(train) / 4,
    }


def main():
    print("CC-JEPA — сенсомоторное заземление (действие -> последствие)\n")
    r = run()
    print(f"[ground] {r['n_objects']} объектов -> {r['n_protos']} поведенческих "
          f"прототипов (сжатие {r['compression']:.0f}x), чистота {r['purity']:.3f}")
    print(f"[understand] предсказание исхода ненаблюдавшихся действий: "
          f"MAE={r['pred_mae']:.3f}, семейство={r['pred_fam_acc']:.3f}")
    print(f"[O(1)] добавление нового понятия: {r['add_us']:.2f} мкс")
    print("\nСмысл слова = последствия действий, а не картинка (ответ Chinese Room).")


if __name__ == "__main__":
    main()
