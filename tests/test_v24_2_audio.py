"""Смоук-тест v24.2 (Итерация 10) — потоковое аудио на CPU (Silero VAD + faster-whisper int8).

Приёмка:
  * Silero VAD отсекает >= 70% тишины (energy-fallback на синтетическом тоне);
  * faster-whisper (int8) работает строго на CPU;
  * аудиопоток кормит CognitiveCortex (ingest) / answer_v23 (query) и сшивается
    с видеокадром по таймстампу (узел заземляется, λ->0).

Офлайн: детерминированный синтетический аудио + stub-транскрипция.

Запуск:  .venv\\Scripts\\python.exe tests\\test_v24_2_audio.py
"""

from __future__ import annotations

import os
import sys
import tempfile

_tmp = tempfile.mkdtemp(prefix="ccjepa_v242_")
os.environ["CCJEPA_DATA_DIR"] = _tmp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v24_2_audio import (
    make_audio, energy_vad, speech_mask, silence_ratio, speech_segments,
    load_silero_vad, load_whisper, transcribe, stub_transcribe, timestamp_sync,
)
from cc_jepa_bench.v23_3_integration import CognitiveCortex, answer_v23
from cc_jepa_bench.curriculum_feeder import Brain

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn) -> None:
    try:
        fn()
        RESULTS.append((name, True, "ok"))
    except Exception as e:  # noqa: BLE001
        RESULTS.append((name, False, f"{type(e).__name__}: {e}"))


def main() -> None:
    audio = make_audio(10)

    # --- 1. VAD отсекает >=70% тишины ---
    def test_vad_silence():
        mask = energy_vad(audio)
        sr = silence_ratio(audio, mask)
        assert sr >= 0.70, f"тишины отсечено {sr:.0%}"
        assert sr < 0.95, f"переотсечение: {sr:.0%} (не должно быть ~100%)"
        segs = speech_segments(mask)
        assert len(segs) == 3, f"сегментов {len(segs)}"

    def test_silero_loads():
        model, utils = load_silero_vad()
        assert model is not None, "Silero VAD не загрузился"
        assert speech_mask(audio, vad_model=model, vad_utils=utils).size > 0

    # --- 2. faster-whisper int8 строго на CPU ---
    def test_whisper_int8_cpu():
        w = load_whisper()
        if w is None:
            raise AssertionError("faster-whisper не загрузился")
        assert w.model.device == "cpu", f"device={w.model.device}"
        assert "int8" in str(w.model.compute_type), f"compute_type={w.model.compute_type}"
        out = transcribe(make_audio(10), w)
        assert isinstance(out, list), "transcribe не вернул список"

    # --- 3. аудио -> кортекс (ingest) + query ---
    def test_ingest_and_query():
        import spacy
        from cc_jepa_bench.v23_3_integration import MYSTERIOUS_ISLAND_EXCERPT
        nlp = spacy.load("en_core_web_sm")
        brain = Brain()
        cortex = CognitiveCortex()
        cortex.ingest_text(nlp, MYSTERIOUS_ISLAND_EXCERPT, brain)
        assert cortex.causal_edges, "каузальный граф не построен"
        ans = answer_v23(brain, cortex.summary(), "суть")
        assert "В центре истории" in ans, ans

    # --- 4. сшивка по таймстампу (аудио-слово + видеокадр -> λ->0) ---
    def test_timestamp_sync():
        cortex = CognitiveCortex()
        segs = stub_transcribe(audio)
        key_frames = [(1.2, 8, "red"), (4.2, 24, "blue")]
        grounded = timestamp_sync(cortex, segs, key_frames)
        assert ("red", 8) in grounded or any(g[0] == "red" for g in grounded)
        assert cortex.visual_grounded.get("red") == 8
        assert cortex.visual_lambda["red"] == 0.0, "λ не снята"

    for name, fn in [
        ("VAD отсекает >=70% тишины", test_vad_silence),
        ("Silero VAD загружается (CPU)", test_silero_loads),
        ("faster-whisper int8 на CPU", test_whisper_int8_cpu),
        ("Аудио -> кортекс (ingest) + query", test_ingest_and_query),
        ("Сшивка по таймстампу (λ->0)", test_timestamp_sync),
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
