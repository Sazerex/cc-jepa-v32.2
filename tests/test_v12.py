"""Смоук-тест v12.0 — Skill Ensemble Resonance: проверка приёмки.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v12.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import (
    KnowledgeGraph, SkillEnsemble, SKILLS, ablation, make_repair_graph,
)

RESULTS: list[tuple[str, bool, str]] = []
EXPECTED = ("cause", "remedy", "tool", "step")


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def test_ensemble_three_skills():
    ens = SkillEnsemble(make_repair_graph(12))
    act, fired, roles = ens.answer("sym_0")
    assert len(fired) >= 3, f"зажжено навыков {len(fired)}"
    assert ens.answer_completeness(roles, EXPECTED) == 1.0


def test_ablation_single_skill_insufficient():
    g = make_repair_graph(12)
    abl = ablation(g, "sym_0", EXPECTED)
    assert all(v < 1.0 for v in abl.values()), f"абляция {abl}"


def test_novel_composition():
    g = make_repair_graph(12)
    g.add("sym_new", "suggests", "cause_new")
    g.add("cause_new", "remedied_by", "remedy_new")
    g.add("remedy_new", "requires", "tool_new")
    g.add("remedy_new", "starts_with", "step_new_a")
    g.add("step_new_a", "then", "step_new_b")
    ens = SkillEnsemble(g)
    _, fired, roles = ens.answer("sym_new")
    assert len(fired) >= 3
    assert ens.answer_completeness(roles, EXPECTED) == 1.0


def test_consolidation_one_prototype():
    ens = SkillEnsemble(make_repair_graph(12))
    for _ in range(3):
        ens.consolidate("sym_0")
    roles, n_proto = ens.recall("sym_0")
    assert n_proto == 1, f"прототипов {n_proto}"
    assert ens.answer_completeness(roles, EXPECTED) == 1.0


def test_compression_scales_with_symptoms():
    for n in (8, 32):
        ens = SkillEnsemble(make_repair_graph(n))
        n_inst = sum(len(v) for v in ens.instances.values())
        assert n_inst / len(SKILLS) == n


def main() -> None:
    for name, fn in [
        ("Ансамбль из 3+ навыков", test_ensemble_three_skills),
        ("Абляция: один навык недостаточен", test_ablation_single_skill_insufficient),
        ("Новая композиция без готового ответа", test_novel_composition),
        ("Консолидация 3 навыка -> 1 прототип", test_consolidation_one_prototype),
        ("Сжатие масштабируется с числом симптомов", test_compression_scales_with_symptoms),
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
