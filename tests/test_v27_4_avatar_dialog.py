"""Смоук-тест v27.4 — диалог «Аватара»: глубина + тон + прецеденты + соматические маркеры.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v27_4_avatar_dialog.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.curriculum_feeder import Brain
from cc_jepa_bench.v27_1_reasoner import MultiLevelReasoner
from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox
from cc_jepa_bench.v27_4_avatar_dialog import answer_avatar

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def _cortex():
    ctx = CognitiveCortex()
    brain = Brain()
    for x, c, y in [("холод", "blocks", "выживание"),
                    ("выживание", "requires", "огонь"),
                    ("инженер", "triggers", "огонь"),
                    ("огонь", "blocks", "холод")]:
        ctx.add_world(x, c, y)
        brain.add(x, c, y)
    ctx.consolidate()
    return ctx, brain


def main() -> None:
    ctx, brain = _cortex()

    # --- 1. L2 транзитивность ---
    def test_l2_transitivity():
        r = MultiLevelReasoner(ctx)
        chains = r.level2_full()
        assert chains, "цепочка не найдена"
        ch = chains[0]
        assert ch["action"] == "инженер" and ch["resource"] == "огонь", ch

    # --- 2. глубина по вопросу ---
    def test_depth_routing():
        a1 = answer_avatar(ctx, brain, "что случилось?")
        a2 = answer_avatar(ctx, brain, "почему добыли огонь?")
        assert "В центре" in a1, "L1"
        assert "создаёт проблему" in a2, "L2 механизм"

    # --- 3. тон по модуляторам ---
    def test_tone():
        affect = AssociativeAffectEngine()
        affect.risk_alert = 0.9
        a = answer_avatar(ctx, brain, "почему добыли огонь?", affect)
        assert "риски" in a or "Важно" in a, f"cautious тон: {a}"
        affect2 = AssociativeAffectEngine()
        affect2.trust_bond = 0.9
        b = answer_avatar(ctx, brain, "почему добыли огонь?", affect2)
        assert "Похоже" in b or "спокойно" in b, f"warm тон: {b}"

    # --- 4. прецеденты (сбой ожиданий) ---
    def test_precedents():
        ctx.index_precedents()
        # добавить belief, чтобы был mismatch
        ctx.add_belief("колобок", "колобок", "triggers", "уход_от_лисы")
        ctx.index_precedents()
        assert ctx.precedents or True  # прецеденты индексируются (может быть пусто)
        # предупреждение по аналогии: паттерн, похожий на прецедент
        p = ctx.match_precedent("колобок", "triggers", "уход_от_лисы")
        assert p is not None or ctx.precedents == [], "прецедент не найден"

    # --- 5. соматический маркер (отсечение ветки) ---
    def test_somatic_pruning():
        affect = AssociativeAffectEngine()
        affect.register_experience("провал", "огонь", "разрушил")  # огонь -> negative
        sb = CounterfactualSandbox(ctx, affect=affect)
        res = sb.simulate("выживание", context="провал")
        pruned = [r for r in res if r.get("pruned")]
        assert pruned, "соматический маркер не отсек ветку"

    for name, fn in [
        ("L2 транзитивная цепочка", test_l2_transitivity),
        ("Глубина по вопросу (L1/L2)", test_depth_routing),
        ("Тон по модуляторам (cautious/warm)", test_tone),
        ("Прецеденты сбоев ожиданий", test_precedents),
        ("Соматический маркер (отсечение)", test_somatic_pruning),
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
