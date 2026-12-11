"""Смоук-тест v23.2 (Итерация 4, часть 2) — L3-абстракция 3-канальных мотивов.

Приёмка:
  * два разных эпизода с одинаковой 3-канальной топологией схлопываются в один
    L3-узел (общий абстрактный прототип без привязки к конкретным сущностям).

Чисто графовый, без LLM/сети.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v23_2_l3.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v23_2_l3 import (
    MOTIF_EPISODE_A, MOTIF_EPISODE_B, channel_wl_colors, collapse_episodes,
    episode_l3_id, l3_factorize,
)

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    # --- 1. Канально-осознанный WL различает роли по каналам ---
    def test_channel_aware_colors():
        col = channel_wl_colors(MOTIF_EPISODE_A)
        assert len(set(col.values())) == 4, f"прототипов {len(set(col.values()))}"

    # --- 2. Два эпизода дают один и тот же L3-идентификатор ---
    def test_same_l3_id():
        assert episode_l3_id(MOTIF_EPISODE_A) == episode_l3_id(MOTIF_EPISODE_B)

    # --- 3. Совместная факторизация схлопывает сущности в общие прототипы ---
    def test_collapse_into_one_l3():
        n_concrete, n_l3, proto_map = collapse_episodes(
            [MOTIF_EPISODE_A, MOTIF_EPISODE_B])
        assert n_concrete == 8 and n_l3 == 4, f"{n_concrete} -> {n_l3}"
        # одна и та же роль -> один L3-узел (без привязки к сущностям)
        assert proto_map["survive"] == proto_map["live"]
        assert proto_map["water"] == proto_map["fire"]
        assert proto_map["pump"] == proto_map["flint"]
        assert proto_map["drought"] == proto_map["cold"]

    # --- 4. L3-прототип отвязан от конкретных сущностей ---
    def test_quotient_is_abstract():
        _, n_proto, quotient = l3_factorize(MOTIF_EPISODE_A)
        # фактор-граф оперирует только индексами каналов, не именами узлов
        assert n_proto == 4
        assert all(isinstance(x, int) and isinstance(z, int)
                   for x, _c, z in quotient)

    for name, fn in [
        ("Канально-осознанный WL: 4 роли различимы", test_channel_aware_colors),
        ("Два эпизода -> один L3-идентификатор", test_same_l3_id),
        ("Сущности схлопываются в общие L3-прототипы", test_collapse_into_one_l3),
        ("L3-прототип отвязан от имён сущностей", test_quotient_is_abstract),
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
