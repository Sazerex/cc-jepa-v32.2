"""Смоук-тест v24.1 (Итерация 9) — визуальный поток на CPU (Key-Frame + DINOv2).

Приёмка:
  * Key-Frame Trigger отсекает >= 70% дублирующих статичных кадров;
  * замороженный DINOv2 работает строго на CPU без backprop (eval + no_grad);
  * последовательность кадров порождает triggers-переход и заземляет текстовый
    узел (снимает неопределённость λ).

Офлайн-fallback: синтетический детерминированный видеопоток; при отсутствии
весов DINOv2 используется пиксельный fallback (без скачивания).

Запуск:  .venv\\Scripts\\python.exe tests\\test_v24_1_vision.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v24_1_vision import (
    make_video, key_frame_trigger, load_dinov2, encode_frames, pixel_features,
    VisualStream,
)
from cc_jepa_bench.v23_3_integration import CognitiveCortex

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    frames = make_video(40)
    keys = key_frame_trigger(frames)

    # --- 1. Key-Frame Trigger отсекает статику ---
    def test_keyframe_skips():
        skip = 1.0 - len(keys) / len(frames)
        assert skip >= 0.7, f"пропущено {skip:.0%} (< 70%)"
        assert len(keys) >= 3, f"мало ключевых кадров: {len(keys)}"

    # --- 2. DINOv2 строго на CPU без backprop ---
    def test_dinov2_cpu():
        model, processor = load_dinov2()
        if model is None:
            # офлайн-fallback: пиксельные признаки (детерминированные)
            feats = pixel_features([frames[0], frames[8]])
            assert feats.shape[0] == 2
            return
        import torch
        assert model.training is False, "модель не в eval()"
        assert not any(p.requires_grad for p in model.parameters()), "параметры обучаемые"
        assert next(model.parameters()).device.type == "cpu", "модель не на CPU"
        feats = encode_frames(model, processor, [frames[8], frames[24]])
        assert feats.shape == (2, 384), f"форма дескриптора {feats.shape}"

    # --- 3. Переход порождает triggers и заземляет узел (λ -> 0) ---
    def test_transition_grounding():
        cortex = CognitiveCortex()
        cortex.add_world("red_object", "triggers", "blue_object")  # книжная гипотеза
        cortex.ground_visual("red_object", 1)
        cortex.ground_visual("blue_object", 2)
        assert cortex.visual_grounded["red_object"] == 1
        assert cortex.visual_lambda["red_object"] == 0.0, "λ не снята"
        out = cortex.observe_transition("red_object", "blue_object")
        assert out["status"] == "confirmed", out
        # противоречие книге -> λ-конфликт
        cx2 = CognitiveCortex()
        cx2.add_world("red_object", "blocks", "blue_object")
        out2 = cx2.observe_transition("red_object", "blue_object")
        assert out2["status"] == "conflict", out2
        assert cx2.visual_lambda["red_object"] >= 0.5, "λ-конфликт не поднят"

    # --- 4. Сквозной VisualStream ---
    def test_visual_stream():
        stream = VisualStream()
        k, feats = stream.process(frames)
        assert len(k) == len(keys)
        assert feats.shape[0] == len(k)

    for name, fn in [
        ("Key-Frame Trigger отсекает >=70% статики", test_keyframe_skips),
        ("DINOv2 строго на CPU без backprop", test_dinov2_cpu),
        ("Переход -> triggers + заземление (λ->0)", test_transition_grounding),
        ("Сквозной VisualStream (кадры->дескрипторы)", test_visual_stream),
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
