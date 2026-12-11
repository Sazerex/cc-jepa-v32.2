"""Смоук-тест v14 — кросс-доменная композиция + аудио/видео заземление.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v14.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cc_jepa_bench.v14_crossmodal import (
    cross_domain_demo, multimodal_demo, MultimodalGrounding, build_concepts,
    generate_multimodal, draw_concept, make_sound,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def test_cross_domain_transfer():
    n_shapes, results, _ = cross_domain_demo(8)
    assert n_shapes == 1
    assert all(comp == 1.0 for _, comp in results.values())


def test_image_to_word():
    m = multimodal_demo()
    assert m["img_acc"] > 0.85
    assert m["snd_acc"] > 0.9


def test_word_grounds_both_modalities():
    concepts = build_concepts(n_geo=45)
    vis, aud = generate_multimodal(concepts, 6, seed=0)
    mem = MultimodalGrounding()
    mem.learn(concepts, 6, vis, aud, seed=0)
    vp, ap = mem.query_word("яблоко", "ru")
    assert vp is not None and ap is not None


def test_cross_modal_image_to_sound():
    m = multimodal_demo()
    assert m["cross_acc"] > 0.85


def test_two_modality_prototypes():
    m = multimodal_demo()
    assert m["vis_protos"] > 40
    assert m["aud_protos"] > 40


def main() -> None:
    for name, fn in [
        ("Навык переносится на 3 домена", test_cross_domain_transfer),
        ("Картинка/звук -> слово", test_image_to_word),
        ("Слово заземлено в две модальности", test_word_grounds_both_modalities),
        ("Кросс-модальный переход картинка->звук", test_cross_modal_image_to_sound),
        ("Прототипы обеих модальностей", test_two_modality_prototypes),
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
