"""Смоук-тест v11.5 — заземлённая среда: проверка приёмки v11-ground.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v11_5.py
Проверяет, что механизм работает: факторизация в прототипы, заземление слов
на 3 языках, картинка -> слово, слово -> кластер, O(1)-добавление языка.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v11_5_grounded import (
    PrototypeMemory, build_concepts, generate_dataset, german_words,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def build(seed=0):
    concepts = build_concepts()
    train_imgs, train_feat, rep = generate_dataset(concepts, 8, seed=seed)
    held_imgs, held_feat, _ = generate_dataset(concepts, 6, seed=1000 + seed)
    mem = PrototypeMemory()
    mem.factorize(train_feat, k=len(concepts), rng=np.random.RandomState(seed))
    labels = mem.assign(train_feat)
    mem.ground(concepts, 8, labels, rep)
    return concepts, mem, held_imgs


def test_compression():
    concepts, mem, _ = build()
    n_protos = len({int(x) for x in mem.assign(
        generate_dataset(concepts, 8, seed=0)[1])})
    assert n_protos == len(concepts), f"прототипов {n_protos} != {len(concepts)}"


def test_image_to_word():
    concepts, mem, held_imgs = build()
    n = len(held_imgs)
    ok = 0
    for i, img in enumerate(held_imgs):
        cid = i // 6
        proto, word = mem.query_image(img, lang="ru")
        if word == concepts[cid].words[1]:
            ok += 1
    acc = ok / n
    assert acc > 0.9, f"img->word ru {acc:.3f}"


def test_three_languages_agree():
    concepts, mem, held_imgs = build()
    proto0, _ = mem.query_image(held_imgs[0], lang="en")
    proto1, _ = mem.query_image(held_imgs[0], lang="ru")
    proto2, _ = mem.query_image(held_imgs[0], lang="zh")
    assert proto0 == proto1 == proto2, "три языка дают разные кластеры"


def test_word_to_cluster():
    concepts, mem, _ = build()
    proto, rep_img = mem.query_word("яблоко", lang="ru")
    assert proto is not None and rep_img is not None, "слово не заземлено"


def test_add_language_o1():
    concepts, mem, _ = build()
    dt, n = mem.add_language(german_words(concepts), "de")
    assert n == len(concepts), f"добавлено {n} ярлыков != {len(concepts)}"
    assert dt < 0.1, f"добавление языка заняло {dt:.3f}s"


def main() -> None:
    for name, fn in [
        ("Факторизация (8 образов -> 1 прототип)", test_compression),
        ("Картинка -> слово (ru, >0.9)", test_image_to_word),
        ("Три языка дают один кластер", test_three_languages_agree),
        ("Слово -> кластер (яблоко)", test_word_to_cluster),
        ("Добавление языка O(1)", test_add_language_o1),
    ]:
        check(name, fn)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 60)
    for name, ok, msg in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  -> {msg}" if not ok else ""))
    print("=" * 60)
    print(f"ИТОГО: {passed}/{len(RESULTS)} пройдено")
    if passed != len(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
