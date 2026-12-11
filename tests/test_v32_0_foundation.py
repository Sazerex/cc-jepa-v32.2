"""Смоук-тест v32.0 — проекция гиперрёбер, морфология, золотой эталон.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v32_0_foundation.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox
from cc_jepa_bench.verbalize_morph import agree_verb, agree_prep, agree_between
from cc_jepa_bench.v32_0_eval import evaluate

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    def test_hyperedge_condition_gating():
        ctx = CognitiveCortex()
        ctx.add_world("препарат", "blocks", "фермент", trend=-1)
        ctx.add_hyperedge(["препарат", "фермент"], "blocks", condition="pH<7", trend=-1)
        ctx.consolidate()
        sb = CounterfactualSandbox(ctx)
        # контекст без условия -> гиперребро неактивно -> участник помечен inactive
        res = sb.simulate("фермент", context="нейтральная среда",
                          hyperedges=ctx.hyperedges)
        inactive = [r for r in res if r.get("inactive")]
        assert inactive, "гиперребро не учтено"

    def test_trend_in_wave():
        ctx = CognitiveCortex()
        ctx.add_world("инсулин", "blocks", "глюкоза", trend=-1)
        ctx.consolidate()
        sb = CounterfactualSandbox(ctx)
        res = sb.simulate("глюкоза")
        assert res, "волна с trend не отработала"

    def test_morph_number():
        assert agree_verb("приводит", "медиаторы") == "приводят"
        assert agree_verb("приводит", "инсулин") == "приводит"

    def test_morph_case():
        assert agree_prep("от", "зайцу").startswith("зайц")
        assert agree_between("гибель колобка").startswith("гибелью")

    def test_eval_metrics():
        m = evaluate()
        assert 0.0 <= m["f1"] <= 1.0
        assert 0.0 <= m["noise_rate"] <= 1.0
        assert m["fabrication_rate"] == 0.0
        assert m["fuzz_edges"] <= 3, "fuzz-набор дал шум"

    for name, fn in [
        ("Гиперрёбра: условие активности", test_hyperedge_condition_gating),
        ("Trend в волне λ", test_trend_in_wave),
        ("Морфология: число глагола", test_morph_number),
        ("Морфология: падеж после предлога", test_morph_case),
        ("Золотой эталон: метрики в [0,1]", test_eval_metrics),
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
