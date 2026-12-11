"""CC-JEPA v24.2 — потоковое аудио на CPU: Silero VAD + faster-whisper (int8).

Итерация 10 (этап «Институт», v24.2): аудиоконтур, дополняющий визуальный поток
v24.1. Механизмы (без backprop, строго CPU):

1. Silero VAD (событийный детектор речи): тишина и фоновый шум пропускаются без
   холостых вычислений (аналог Key-Frame Trigger). Офлайн-fallback — энергетический
   VAD по RMS (детерминированный).
2. faster-whisper в int8 на CPU (модель base/small, авто-загрузка + локальный кэш)
   — распознавание только речевых сегментов.
3. Сшивка с CognitiveCortex: режим `ingest` (речь -> ingest_text) и `query`
   (вопрос -> answer_v23/WaveAdvisor); кросс-модальный `timestamp_sync` (слово в
   момент активного ключевого кадра -> узел заземляется визуальным прототипом,
   λ -> 0).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v24_2_audio.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

WHISPER_MODEL = "base"
WHISPER_COMPUTE = "int8"


# ---------------------------------------------------------------- синтетический аудио
def make_audio(n_sec=10, sr=16000):
    """Детерминированный синтетический аудио: 3 коротких «речевых» сегмента
    (постоянный тон) + тишина между ними (~15% речи, 85% тишины)."""
    audio = np.zeros(int(n_sec * sr), dtype=np.float32)
    for start, end in [(1.0, 1.5), (4.0, 4.5), (7.0, 7.5)]:
        n = int((end - start) * sr)
        t = np.arange(n) / sr
        audio[int(start * sr):int(end * sr)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    return audio


def read_audio(path, sr=16000):
    """Загрузка реального аудио (soundfile/torchaudio); None, если нет."""
    try:
        import soundfile as sf
        a, _ = sf.read(path, dtype="float32")
        return a
    except Exception:
        pass
    try:
        import torchaudio
        a, s = torchaudio.load(path)
        return a[0].numpy().astype(np.float32)
    except Exception:
        return None


# ---------------------------------------------------------------- Silero VAD (CPU)
def load_silero_vad():
    """Silero VAD (CPU). Пробует пакет silero-vad, затем torch.hub. Возвращает
    (model, utils) или (None, None) при отсутствии (офлайн)."""
    try:
        import torch
        from silero_vad import load_silero_vad as _load, get_speech_timestamps as _gst
        model = _load()
        model.eval()
        return model, (_gst,)
    except Exception:
        pass
    try:
        import torch
        model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad",
                                      model="silero_vad", force_reload=False,
                                      trust_repo=True)
        model.eval()
        return model, utils
    except Exception:
        return None, None


def silero_speech_mask(audio, model, utils, sr=16000):
    """Булева маска речи по Silero VAD (CPU)."""
    import torch
    a = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    get_speech_timestamps = utils[0]
    ts = get_speech_timestamps(a, model, sampling_rate=sr)
    mask = np.zeros(len(audio), dtype=bool)
    for seg in ts:
        mask[int(seg["start"]):int(seg["end"])] = True
    return mask


def energy_vad(audio, sr=16000, win=0.02, thr=0.02):
    """Энергетический fallback-VAD: RMS в окнах > порога -> речь."""
    audio = np.asarray(audio, dtype=np.float32)
    ws = max(1, int(sr * win))
    mask = np.zeros(len(audio), dtype=bool)
    for i in range(0, len(audio) - ws + 1, ws):
        rms = float(np.sqrt(np.mean(audio[i:i + ws] ** 2)))
        if rms > thr:
            mask[i:i + ws] = True
    return mask


def speech_mask(audio, sr=16000, vad_model=None, vad_utils=None):
    """Единая точка VAD: Silero при наличии, иначе energy-fallback."""
    if vad_model is not None and vad_utils is not None:
        try:
            return silero_speech_mask(audio, vad_model, vad_utils, sr)
        except Exception:
            pass
    return energy_vad(audio, sr)


def silence_ratio(audio, mask):
    """Доля тишины (не-речи) в аудио — «процент отсечённой тишины»."""
    if len(audio) == 0:
        return 0.0
    return 1.0 - float(mask.sum()) / len(mask)


def speech_segments(mask, sr=16000, min_sec=0.1):
    """Непрерывные речевые сегменты [(start_sec, end_sec)] из маски."""
    segs = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if (j - i) / sr >= min_sec:
                segs.append((i / sr, j / sr))
            i = j
        else:
            i += 1
    return segs


# ---------------------------------------------------------------- faster-whisper (int8, CPU)
def load_whisper(model_size=WHISPER_MODEL, compute_type=WHISPER_COMPUTE):
    """faster-whisper на CPU в int8. Возвращает модель или None (офлайн)."""
    try:
        from faster_whisper import WhisperModel
        return WhisperModel(model_size, device="cpu", compute_type=compute_type)
    except Exception:
        return None


def transcribe(audio, model, sr=16000):
    """Транскрипция: список (start, end, text)."""
    a = np.asarray(audio, dtype=np.float32)
    segs, _info = model.transcribe(a, language=None, beam_size=1)
    return [(float(s.start), float(s.end), s.text.strip()) for s in segs]


def stub_transcribe(audio, sr=16000):
    """Детерминированная заглушка (офлайн): предзаданные сегменты речи."""
    segs = speech_segments(speech_mask(audio, sr), sr)
    script = ["a red object appears", "a blue object appears", "what happened"]
    return [(s, e, script[i % len(script)]) for i, (s, e) in enumerate(segs)]


# ---------------------------------------------------------------- сшивка с кортексом
def timestamp_sync(cortex, segments, key_frames):
    """Кросс-модальная сшивка по таймстампу.

    key_frames: [(timestamp, proto_id, label)] — активные ключевые кадры VisualStream.
    segments: [(start, end, text)] — распознанная речь.
    Слово в сегменте, совпадающее (стем) с меткой ближайшего по времени ключевого
    кадра, заземляется этим визуальным прототипом (λ -> 0).
    """
    grounded = []
    for start, end, text in segments:
        mid = (start + end) / 2
        nearest = min(key_frames, key=lambda kf: abs(kf[0] - mid))
        ts, proto_id, label = nearest
        for w in text.lower().split():
            w = w.strip(".,;:!?\"'()[]")
            from cc_jepa_bench.v19_1_self_learning_parser import stem_match
            if stem_match(w, label):
                cortex.ground_visual(w, proto_id)
                grounded.append((w, proto_id, round(ts, 2)))
    return grounded


class AudioStream:
    """Silero VAD + faster-whisper + сшивка — одной обёрткой."""

    def __init__(self, whisper_size=WHISPER_MODEL, compute_type=WHISPER_COMPUTE):
        self.vad_model, self.vad_utils = load_silero_vad()
        self.whisper = load_whisper(whisper_size, compute_type)
        self.silence_cut = 0.0
        self.segments = []

    def process(self, audio, sr=16000, mode="ingest", cortex=None, brain=None, nlp=None,
                key_frames=None, question=None):
        """Полный цикл: VAD -> сегменты речи -> whisper -> ingest/query.

        mode='ingest': речь -> cortex.ingest_text; mode='query': вопрос -> answer_v23.
        """
        mask = speech_mask(audio, sr, self.vad_model, self.vad_utils)
        self.silence_cut = silence_ratio(audio, mask)
        segs = speech_segments(mask, sr)
        self.segments = []
        answers = []
        for (s, e) in segs:
            chunk = np.asarray(audio, dtype=np.float32)[int(s * sr):int(e * sr)]
            if self.whisper is not None:
                try:
                    for st, en, txt in transcribe(chunk, self.whisper, sr):
                        self.segments.append((s + st, s + en, txt))
                except Exception:
                    self.segments = stub_transcribe(audio, sr)
                    break
            else:
                self.segments = stub_transcribe(audio, sr)
                break
        if key_frames:
            self.grounded = timestamp_sync(cortex, self.segments, key_frames) if cortex else []
        if mode == "ingest" and cortex is not None and brain is not None and nlp is not None:
            for _s, _e, txt in self.segments:
                cortex.ingest_text(nlp, txt, brain)
        elif mode == "query":
            from cc_jepa_bench.v23_3_integration import answer_v23
            q = question or " ".join(t for _s, _e, t in self.segments)
            if cortex is not None and brain is not None:
                answers.append(answer_v23(brain, cortex.summary(), q))
        return {"silence_cut": round(self.silence_cut, 2),
                "segments": self.segments,
                "answers": answers,
                "grounded": getattr(self, "grounded", [])}


def main():
    print("CC-JEPA v24.2 — потоковое аудио на CPU (Silero VAD + faster-whisper int8)\n")
    audio = make_audio(10)
    stream = AudioStream()
    vad = "Silero" if stream.vad_model is not None else "energy-fallback"
    print(f"  VAD: {vad}; whisper: "
          f"{'faster-whisper int8' if stream.whisper else 'stub (офлайн)'}")
    res = stream.process(audio)
    print(f"  отсечено тишины: {res['silence_cut']:.0%}")
    print(f"  сегменты: {res['segments']}")


if __name__ == "__main__":
    main()
