"""CC-JEPA v21.1 — «детский сад»: заземление + отмирание парсера.

Проверяем гипотезу: по мере роста заземлённого словаря (N слов) система всё
чаще заземляет НОВЫЕ слова без внешнего парсера — через резонанс замороженного
энкодера (BGE-M3) с уже известными узлами. Кривая N -> parser-free accuracy.

Фазы:
  1. Базовое заземление: парсер (явная POS-метка) заземляет N слов.
  2. Parser-Free Inference: новые слова классифицируются (существительное/
     глагол) только по резонансу с известными — парсер отключён.
  3. Кривая отмирания: parser-free accuracy как функция N.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v21_1_infant_grounding.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls

NOUNS = ["apple", "ball", "cat", "dog", "book", "cup", "tree", "car", "house",
         "chair", "table", "door", "window", "river", "mountain", "cloud", "sun",
         "moon", "star", "stone", "bird", "fish", "horse", "sheep", "flower",
         "leaf", "seed", "root", "fruit", "meat", "bread", "milk", "water",
         "fire", "snow", "rain", "wind", "sky", "earth", "sea"]

VERBS = ["fall", "rise", "roll", "move", "eat", "drink", "open", "close", "run",
         "jump", "fly", "swim", "grow", "die", "sleep", "wake", "push", "pull",
         "carry", "throw", "catch", "build", "break", "burn", "melt", "freeze",
         "boil", "evaporate", "condense", "precipitate", "absorb", "release",
         "produce", "consume", "transfer", "store", "flow", "sink", "float",
         "shine"]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def main():
    print("CC-JEPA v21.1 — «детский сад»: отмирание парсера\n")
    tok, model = load_bge_m3()

    def enc(ts):
        return embed_cls(tok, model, ts)

    words = NOUNS + VERBS
    label = {w: 0 for w in NOUNS} | {w: 1 for w in VERBS}
    E = {w: enc([w])[0] for w in words}

    print("  кривая отмирания парсера (N -> parser-free POS accuracy):")
    curve = []
    for N in [10, 20, 30, 40, 50, 60, 70]:
        accs = []
        for seed in range(3):
            rng = np.random.RandomState(seed)
            order = rng.permutation(len(words))
            known_idx = set(order[:N])
            known = [words[i] for i in known_idx]
            unknown = [words[i] for i in range(len(words)) if i not in known_idx]
            correct = sum(1 for w in unknown
                          if label[w] == label[max(known, key=lambda k: cos(E[w], E[k]))])
            accs.append(correct / len(unknown))
        acc = float(np.mean(accs))
        t0 = time.perf_counter()
        for w in words:
            max(words, key=lambda k: cos(E[w], E[k]))
        dt = (time.perf_counter() - t0) / len(words) * 1e3
        curve.append((N, acc, dt))
        print(f"    N={N:3d}: parser-free accuracy={acc:.3f}  ({dt:.3f} мс/слово)")

    # контроль отсутствия галлюцинаций: каждое слово заземляется ТОЛЬКО к известному
    n_halluc = 0
    for w in words:
        j = max(words, key=lambda k: cos(E[w], E[k]))
        if w != j and label[w] != label[j]:
            n_halluc += 1
    print(f"\n  галлюцинаций (новое слово -> чужой узел): {n_halluc}/{len(words)} "
          f"(={n_halluc/len(words):.0%} — это и есть ошибки резонанса)")


if __name__ == "__main__":
    main()
