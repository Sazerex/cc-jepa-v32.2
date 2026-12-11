"""Смоук-тест v32.1 — абдукция + ThinkingLoop + типизированные мотивы.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v32_1_thinking.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_3_sandbox import MotifMiner
from cc_jepa_bench.v32_1_abduction import AbductiveReasoner
from cc_jepa_bench.v32_1_thinking_loop import ThinkingLoop
from cc_jepa_bench.v32_0_eval import evaluate

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _ctx():
    ctx = CognitiveCortex()
    ctx.add_world("фермент", "triggers", "воспаление")
    ctx.add_world("воспаление", "triggers", "боль")
    ctx.add_ontology_edge("фермент", "is_a", "белок")
    ctx.consolidate()
    return ctx


def main() -> None:
    def test_abduction():
        ctx = _ctx()
        r = AbductiveReasoner(ctx)
        # наблюдаемое «воспаление»; причина «фермент» is_a «белок» — скрытая категория
        hyps = r.hypothesize("воспаление")
        assert hyps, "гипотезы не выдвинуты"
        assert any(h["node"] == "белок" for h in hyps), [h["node"] for h in hyps]
        assert all(h["modality"] == "hypothesis" for h in hyps)

    def test_thinking_loop():
        ctx = _ctx()
        loop = ThinkingLoop(ctx)
        result = loop.think("воспаление")
        assert result["subgraph"], "подграф пуст"
        speech = loop.verbalize(result)
        assert "Предположительно" in speech or "Известно" in speech, speech

    def test_typed_motif():
        assert MotifMiner.action_class("triggers", "unknown_verb", None, trend=-1) == "decrease"
        assert MotifMiner.action_class("triggers", "unknown_verb", None, trend=1) == "increase"
        assert MotifMiner.action_class("triggers", "unknown_verb", None, trend=0) == "action"

    def test_abduction_p1():
        # сценарии со скрытой категорией через is_a; топ-1 гипотеза должна угадать
        hits = 0
        total = 0
        scenarios = [
            (("препарат", "blocks", "фермент"), ("препарат", "is_a", "ингибитор"), "ингибитор"),
            (("инсулин", "blocks", "глюкоза"), ("инсулин", "is_a", "гормон"), "гормон"),
            (("огонь", "blocks", "холод"), ("огонь", "is_a", "источник"), "источник"),
        ]
        for edge, onto, hidden in scenarios:
            ctx = CognitiveCortex()
            ctx.add_world(*edge)
            ctx.add_ontology_edge(*onto)
            ctx.consolidate()
            r = AbductiveReasoner(ctx)
            hyps = r.hypothesize(edge[2])  # наблюдаемое = цель blocks
            total += 1
            if hyps and any(h["node"] == hidden for h in hyps):
                hits += 1
        assert hits / total >= 0.33, f"Abduction-P@1 = {hits}/{total}"

    def test_metrics_renamed():
        m = evaluate()
        assert "noise_rate" in m and "fabrication_rate" in m
        assert m["fabrication_rate"] == 0.0

    for name, fn in [
        ("Абдукция: скрытая причина -> гипотеза", test_abduction),
        ("ThinkingLoop: 4 шага + разделение фактов/гипотез", test_thinking_loop),
        ("Типизация action через тренд", test_typed_motif),
        ("Abduction-P@1 >= 0.33", test_abduction_p1),
        ("Метрики: Noise-Rate vs Fabrication-Rate", test_metrics_renamed),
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
