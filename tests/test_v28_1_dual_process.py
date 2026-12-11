"""Смоук-тест v28.1 — Dual-Process (CogKR) + N-арные гиперрёбра + доводки v28.0.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v28_1_dual_process.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v23_6_smart_extractor import (
    extract_causality_ud, load_ru_nlp, _condition_of,
)
from cc_jepa_bench.v28_1_dual_process import DualProcessReasoner, HyperEdge

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _ctx():
    ctx = CognitiveCortex()
    for x, c, y in [("препарат", "blocks", "фермент"),
                    ("фермент", "triggers", "воспаление"),
                    ("воспаление", "triggers", "боль")]:
        ctx.add_world(x, c, y, trend=-1 if c == "blocks" else 0)
    ctx.add_ontology_edge("препарат", "is_a", "лекарство")
    ctx.consolidate()
    return ctx


def main() -> None:
    nlp = load_ru_nlp()

    def test_ud_inhibit_blocks():
        if not nlp:
            return
        events = extract_causality_ud("Цианиды ингибируют цитохромоксидазу.", nlp)
        assert any(e["c"] == "blocks" and "цитохромоксидазу" in e["y"] for e in events), events

    def test_condition_full_np():
        cond = _condition_of("инсулин снижает глюкозу при повышенном уровне глюкозы")
        assert cond and "уровне" in cond and "глюкозы" in cond, cond

    def test_dual_process():
        ctx = _ctx()
        out = DualProcessReasoner(ctx).reason("препарат")
        assoc = [n for n, _a in out["assoc"]]
        assert "фермент" in assoc, "Фаза 1 не нашла связанный узел"
        assert "лекарство" in assoc, "Фаза 1 без наследования is_a"
        assert out["verdicts"], "Фаза 2 без вердиктов"
        assert out["best"] is not None, "Фаза 2 без контрфактической проверки"

    def test_hyperedge():
        h = HyperEdge(["препарат", "фермент"], "blocks", condition="pH<7",
                      trend=-1, context="внеклеточная среда")
        d = h.to_dict()
        assert len(d["participants"]) == 2 and d["relation"] == "blocks"
        assert d["condition"] == "pH<7" and d["trend"] == -1

    for name, fn in [
        ("«ингибируют» -> blocks (spaCy+pymorphy3)", test_ud_inhibit_blocks),
        ("Полная именная группа условия", test_condition_full_np),
        ("Dual-Process: Фаза 1 + Фаза 2", test_dual_process),
        ("N-арное гиперребро", test_hyperedge),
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
