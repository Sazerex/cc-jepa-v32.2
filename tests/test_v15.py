"""Смоук-тест v15 — минимальный слайс (текст→граф→ответ, 3 языка).

Требует замороженный sentence-энкодер (скачивается при первом запуске run_v15.py).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v15.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v15_text_graph import (
    load_text_encoder, embed, ENTITIES, entailment_spike, build_graph,
    traverse, render,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    try:
        tok, model = load_text_encoder()
    except Exception as e:  # noqa: BLE001
        print(f"SKIP: энкодер недоступен ({e})")
        return

    keys = list(ENTITIES)
    emb = embed(tok, model, [ENTITIES[k][0] for k in keys])
    emb = {k: emb[i] for i, k in enumerate(keys)}
    ent_acc = entailment_spike(emb)
    g = build_graph()

    def test_entailment():
        assert ent_acc > 0.9, f"entailment {ent_acc:.3f}"

    def test_multihop():
        steps, ans = traverse(g, "apple", ["is_a", "grows_on"])
        assert ans == "tree", f"answer {ans}"

    def test_onehop():
        steps, ans = traverse(g, "cat", ["eats"])
        assert ans == "fish"

    def test_three_languages():
        steps, ans = traverse(g, "apple", ["has_color"])
        assert steps and ans == "red"
        ru = render(steps, ans, "ru")
        zh = render(steps, ans, "zh")
        assert "красный" in ru and "红色" in zh

    for name, fn in [
        ("1 бит entailment разделяет истину/подмену (>0.9)", test_entailment),
        ("multi-hop recall (apple->fruit->tree)", test_multihop),
        ("one-hop recall (cat->fish)", test_onehop),
        ("ответ на 3 языках", test_three_languages),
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
