"""Смоук-тест v19.0 — нативный мультиязычный парсер (CPU).

Запуск:  .venv\\Scripts\\python.exe tests\\test_native_parser.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.native_parser import NativeStructuralParser, detect_lang, head_noun_en

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    parser = NativeStructuralParser()

    def test_lang_detection():
        assert detect_lang("The cat is") == "en"
        assert detect_lang("Вода и пар") == "ru"
        assert detect_lang("植物需要阳光") == "zh"

    def test_en():
        _, ts = parser.parse_text("The cat is a mammal. Fish live in water.")
        rels = {r for _, _, r, _, _ in ts}
        assert "is_a" in rels and "lives_in" in rels

    def test_head_noun():
        assert head_noun_en("86% of global evaporation") == "evaporation"
        assert head_noun_en("latent heat") == "heat"

    def test_ru_zh():
        _, ts = parser.parse_text("Вода испаряется из океана.")
        assert any(r == "evaporates_from" for _, _, r, _, _ in ts)
        _, ts = parser.parse_text("植物需要阳光。")
        assert any(r == "needs" for _, _, r, _, _ in ts)

    for name, fn in [
        ("Автоопределение языка EN/RU/ZH", test_lang_detection),
        ("EN-парсинг (is_a, lives_in)", test_en),
        ("Head-noun EN (of-правило)", test_head_noun),
        ("RU и ZH парсинг", test_ru_zh),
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
