"""Смоук-тест v27 — архитектура «ИИ-Аватар» (4 блока, 0-LLM).

Приёмка:
  * полные именные группы + цель/причина (эпизодный читатель);
  * 4-уровневое рассуждение (L1-L4);
  * «механизм булочной»: один стимул в двух контекстах -> разная валентность и тон;
  * песочница (лучшая траектория) + InvariantMiner (закон без исключений).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v27_avatars.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_5_episodes import extract_causality_ru_rich, extract_quantities
from cc_jepa_bench.v23_3_integration import CognitiveCortex
from cc_jepa_bench.v27_1_reasoner import MultiLevelReasoner
from cc_jepa_bench.v27_2_affect import AssociativeAffectEngine
from cc_jepa_bench.v27_3_sandbox import CounterfactualSandbox, InvariantMiner

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- 1. полные именные группы + цель/причина ---
    def test_rich_extraction():
        text = ("Ветер разрушил оболочку воздушного шара. "
                "Инженер добыл огонь, чтобы согреться от холода.")
        rich = extract_causality_ru_rich(text)
        assert any("воздушного шара" in e["y_phrase"] for e in rich), "генитив отрезан"
        fire = [e for e in rich if e["surface"].startswith("добыл")][0]
        assert fire["purpose"] and "согреть" in fire["purpose"], "цель не захвачена"
        assert fire["cause"] and "холод" in fire["cause"], "причина не захвачена"

    def test_quantities():
        q = extract_quantities("Доза амоксициллина для детей 30 мг/кг/сутки в 2 приема.")
        assert q and q[0]["value"] == "30" and "мг" in q[0]["unit"]

    # --- 2. 4-уровневое рассуждение ---
    def test_reasoner():
        ctx = CognitiveCortex()
        for x, c, y in [("холод", "blocks", "выживание"),
                        ("выживание", "requires", "огонь"),
                        ("инженер", "triggers", "огонь"),
                        ("огонь", "blocks", "холод")]:
            ctx.add_world(x, c, y)
        ctx.consolidate()
        r = MultiLevelReasoner(ctx)
        assert len(r.level1()) == 4, "L1 факты"
        assert r.level2(), "L2 механизм"
        assert isinstance(r.level3(), list), "L3 паттерны"
        assert isinstance(r.level4(), dict), "L4 мета"

    # --- 3. «механизм булочной» ---
    def test_bakery_affect():
        eng = AssociativeAffectEngine()
        a = eng.register_experience("уютный визит", "булочная", "уютно")
        b = eng.register_experience("пожар", "булочная", "пожар")
        assert a > 0 and b < 0, f"valence a={a}, b={b}"
        assert eng.valence_of("уютный визит", "булочная") != \
               eng.valence_of("пожар", "булочная")
        # нейтральный стимул без опыта = 0
        assert eng.valence_of("любой контекст", "новый стимул") == 0.0

    def test_neuromodulators():
        eng = AssociativeAffectEngine()
        eng.register_experience("успех", "дело", "достиг")
        assert eng.trust_bond > 0, "окситоцин не вырос"
        eng.register_experience("провал", "дело", "разрушил")
        assert eng.risk_alert > 0, "кортизол не вырос"

    # --- 4. песочница + инвариант ---
    def test_sandbox():
        ctx = CognitiveCortex()
        for x, c, y in [("выживание", "requires", "вода"),
                        ("выживание", "requires", "огонь"),
                        ("выживание", "requires", "укрытие"),
                        ("холод", "blocks", "выживание")]:
            ctx.add_world(x, c, y)
        ctx.consolidate()
        sb = CounterfactualSandbox(ctx)
        res = sb.simulate("выживание")
        assert res, "песочница пуста"
        assert sb.best_action("выживание") is not None

    def test_invariant():
        ep1 = [("выживание", "requires", "вода"), ("огонь", "blocks", "холод")]
        ep2 = [("дом", "requires", "фундамент"), ("дождь", "blocks", "дом")]
        inv = InvariantMiner().mine([ep1, ep2])
        assert inv, "инвариант не найден"
        assert all(cnt == 2 for _sig, cnt in inv), "инвариант не без исключений"

    for name, fn in [
        ("Полные именные группы + цель/причина", test_rich_extraction),
        ("Извлечение величин (мг/кг/сутки)", test_quantities),
        ("4-уровневое рассуждение L1-L4", test_reasoner),
        ("«Булочная»: контекстная валентность", test_bakery_affect),
        ("Нейромодуляторы (кортизол/окситоцин)", test_neuromodulators),
        ("Песочница: лучшая траектория", test_sandbox),
        ("InvariantMiner: закон без исключений", test_invariant),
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
