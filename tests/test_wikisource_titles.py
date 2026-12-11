"""Смоук-тест — авторезолюция канонических заголовков русской Викитеки.

Проверяет, что загрузчик (text_sources.resolve_wikisource_title) скачивает
сказки Афанасьева с первого раза и не обрезает текст (трансклюзии с ФЭБ
разворачиваются через action=parse). Требует сеть; при CCJEPA_OFFLINE=1 — SKIP.

Запуск:  .venv\\Scripts\\python.exe tests\\test_wikisource_titles.py
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.text_sources import resolve_wikisource_title, WIKISOURCE_CANON

RESULTS: list[tuple[str, bool, str]] = []

# представительный набор (сказки Афанасьева с трансклюзиями + канонические замены)
CASES = [
    ("Репка", "Народные русские сказки (Афанасьев)/Репка"),
    ("Колобок", "Народные русские сказки (Афанасьев)/Колобок"),
    ("Теремок", "Народные русские сказки (Афанасьев)/Терем мухи"),
    ("Курочка Ряба", "Народные русские сказки (Афанасьев)/Курочка"),
    ("Гуси-лебеди", "Народные русские сказки (Афанасьев)/Гуси-лебеди"),
]


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        print("SKIP: офлайн-режим")
        return
    fetched = {}
    for short, canon in CASES:
        try:
            got, txt = resolve_wikisource_title(short)
            fetched[short] = (got, txt)
        except Exception as e:  # noqa: BLE001
            fetched[short] = (None, "")
            print(f"  (сеть недоступна для «{short}»: {type(e).__name__})")
        time.sleep(1.0)

    if all(t is None for t, _ in fetched.values()):
        print("SKIP: сеть недоступна")
        return

    def test_canonical_map():
        assert set(WIKISOURCE_CANON) >= {"Репка", "Теремок", "Курочка Ряба"}

    def test_afanasyev_resolves():
        for short, canon in CASES:
            got, txt = fetched[short]
            assert got == canon, f"{short}: {got} != {canon}"
            assert len(txt) > 200, f"{short}: текст обрезан ({len(txt)} симв.)"

    def test_teremok_renamed():
        # «Теремок» в сборнике Афанасьева называется «Терем мухи»
        got, _ = fetched["Теремок"]
        assert got.endswith("/Терем мухи")

    for name, fn in [
        ("Каноническая карта заголовков", test_canonical_map),
        ("Сказки Афанасьева скачиваются полностью", test_afanasyev_resolves),
        ("«Теремок» -> «Терем мухи» (канон)", test_teremok_renamed),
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
