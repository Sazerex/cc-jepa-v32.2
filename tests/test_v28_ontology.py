"""Смоук-тест v28.0 — гипер-квалификаторы + онтологические каналы (Вариант А).

Приёмка: квалификаторы (trend/condition) хранятся и рендерятся; структурные каналы
(is_a/part_of/…) добавляются; наследование по is_a/part_of в SpreadingActivation;
таксономические корни защищены от затухания в ConsolidationEngine.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v28_ontology.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.curriculum_feeder import Brain
from cc_jepa_bench.v23_6_smart_extractor import extract_ontology
from cc_jepa_bench.v27_5_inference import SpreadingActivation
from cc_jepa_bench.v27_6_consolidation import ConsolidationEngine
from cc_jepa_bench.v27_4_avatar_dialog import answer_avatar
from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _ctx():
    ctx = CognitiveCortex()
    brain = Brain()
    # каузальные + квалификатор trend=-1
    ctx.add_world("инсулин", "blocks", "глюкоза", surface="снижает глюкозу",
                  trend=-1)
    brain.add("инсулин", "blocks", "глюкоза")
    # онтология
    ctx.add_ontology_edge("инсулин", "is_a", "гормон")
    ctx.add_ontology_edge("глюкоза", "part_of", "метаболизм")
    ctx.consolidate()
    return ctx, brain


def main() -> None:
    ctx, brain = _ctx()

    # --- 1. квалификаторы ---
    def test_qualifiers():
        q = ctx.qualifiers.get(("инсулин", "blocks", "глюкоза"))
        assert q and q["trend"] == -1, q
        s = ctx.summary()
        assert any(e.get("qualifiers") for e in s["causal"]), "qualifiers не в summary"

    # --- 2. онтологические каналы ---
    def test_ontology():
        assert len(ctx.ontology_edges) == 2
        assert any(c == "is_a" for x, c, y in ctx.ontology_edges)

    def test_extract_ontology():
        onto = extract_ontology("Инсулин является гормоном. Глюкоза входит в метаболизм.")
        assert any(c == "is_a" for x, c, y in onto)
        assert any(c == "part_of" for x, c, y in onto)

    # --- 3. наследование в SpreadingActivation ---
    def test_inheritance():
        ranked = SpreadingActivation().activate(ctx, "инсулин")
        nodes = [n for n, _a in ranked]
        assert "гормон" in nodes, f"нет наследования is_a: {nodes}"

    # --- 4. защита таксономических корней ---
    def test_taxonomic_protection():
        kept, _ = ConsolidationEngine(keep_frac=0.8).consolidate(ctx)
        assert "гормон" in kept and "инсулин" in kept, f"таксономия затухла: {kept}"

    # --- 5. рендер квалификатора (снижает + условие) ---
    def test_render_condition():
        ctx2 = CognitiveCortex()
        brain2 = Brain()
        ctx2.add_world("инсулин", "blocks", "глюкоза", surface="снижает глюкозу",
                       trend=-1, condition="повышенном уровне")
        brain2.add("инсулин", "blocks", "глюкоза")
        ctx2.consolidate()
        s = ctx2.summary()
        # квалификатор в summary
        q = next(e["qualifiers"] for e in s["causal"] if e.get("qualifiers"))
        assert q["trend"] == -1 and q["condition"] == "повышенном уровне", q
        # рендер surface «снижает»
        from cc_jepa_bench.verbalize import _render_edge
        assert "снижает" in _render_edge("инсулин", "blocks", "глюкоза",
                                         "снижает глюкозу", lang="ru"), "не рендерится trend"

    for name, fn in [
        ("Квалификаторы (trend) хранятся", test_qualifiers),
        ("Онтологические каналы (is_a/part_of)", test_ontology),
        ("Извлечение онтологии из текста", test_extract_ontology),
        ("Наследование is_a в SpreadingActivation", test_inheritance),
        ("Таксономия защищена от затухания", test_taxonomic_protection),
        ("Рендер квалификатора (снижает)", test_render_condition),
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
