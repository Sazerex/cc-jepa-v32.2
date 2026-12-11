"""CC-JEPA — двухступенчатый Ollama-учитель (специализированные модели).

Итерация 7 (v19.1/v21.1 «Детский сад → Школа → Институт»): заменяем медленную 27B
на быструю двухступенчатую связку специализированных учителей без обрезки JSON:

  * Ступень A — `nuextract` (быстрый структурный экстрактор графов):
    массовое извлечение триплетов requires/triggers/blocks на обучающих главах.
  * Ступень B — `phi4-mini` (логический/каузальный эксперт):
    неявная логика, причинно-следственные цепочки, Theory of Mind (belief
    персонажей), разрешение конфликтов графа (λ > 0.4).

Автодокачка: ensure_models() проверяет /api/tags и `ollama pull`-ит недостающие.
Защита от обрезки JSON: нативный format="json", чанки ~1200–1500 символов,
num_predict 512–768.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\ollama_teacher.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v15_llm_teacher import normalize
from cc_jepa_bench.v15_1 import rel_key

OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen3.8-27b:latest"      # прежняя (fallback)

# Специализированная связка (Итерация 7)
MODEL_A = "nuextract"             # Ступень A: структурный экстрактор графов
MODEL_B = "phi4-mini"             # Ступень B: логико-каузальный эксперт + ToM

# Мультиязычная модель для русских источников (Итерация 8): тот же format="json"
MODEL_RU = "qwen3.5:4b"
MODEL_RU_FALLBACK = "qwen3:8b"


def detect_lang(text):
    """Определить язык чанка: кириллица -> 'ru', иначе 'en'."""
    sample = (text or "")[:400].lower()
    cyr = sum(1 for c in sample if "а" <= c <= "я" or c == "ё")
    lat = sum(1 for c in sample if "a" <= c <= "z")
    return "ru" if cyr > lat else "en"


def resolve_ru_model():
    """Выбрать RU-модель: qwen3.5:4b при наличии, иначе qwen3:8b."""
    have = _tags()
    if "qwen3.5" in have:
        return MODEL_RU
    if "qwen3" in have:
        return MODEL_RU_FALLBACK
    return MODEL_RU


def _tags():
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=10) as r:
            d = json.load(r)
        return {m["name"].split(":")[0] for m in d.get("models", [])}
    except Exception:
        return set()


def ensure_models(models=(MODEL_A, MODEL_B, MODEL_RU)):
    """Проверить наличие моделей в Ollama и автоматически докачать недостающие."""
    have = _tags()
    for m in models:
        base = m.split(":")[0]
        if base in have:
            continue
        print(f"  докачка модели «{m}» ...", flush=True)
        subprocess.run(["ollama", "pull", m], check=True)


def ollama_generate(prompt, model=MODEL, temperature=0.0, num_predict=1024,
                    format_json=False):
    if os.environ.get("CCJEPA_OFFLINE") == "1":
        raise RuntimeError("CCJEPA_OFFLINE=1: сеть/LLM отключены")
    data = {"model": model, "prompt": prompt, "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
            "think": False}
    if format_json:
        data["format"] = "json"  # нативный режим: Ollama гарантирует валидный JSON
    req = urllib.request.Request(OLLAMA_URL + "/api/generate",
                                 data=json.dumps(data).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r).get("response", "")


def extract_heads_ollama(text, model=MODEL, num_predict=1024):
    prompt = (
        "Extract factual triples from the text. For each subject and object, also "
        "give its head concept: the single main noun/word it refers to "
        "(e.g. \"86% of global evaporation\" -> \"evaporation\", \"latent heat\" -> \"heat\", "
        "\"condensation phase\" -> \"condensation\").\n"
        "Answer with ONLY a JSON array of {\"s\":..., \"head_s\":..., \"r\":..., "
        "\"o\":..., \"head_o\":...}, no other text.\n\n"
        f"Text: {text}"
    )
    resp = ollama_generate(prompt, model=model, num_predict=num_predict)
    m = re.search(r"\[.*\]", resp, re.DOTALL)
    if not m:
        return [], resp
    try:
        triples = json.loads(m.group(0))
    except json.JSONDecodeError:
        return [], resp
    out = []
    for t in triples:
        s = normalize(t.get("s", ""))
        hs = normalize(t.get("head_s", "") or t.get("s", ""))
        r = rel_key(t.get("r", ""))
        o = normalize(t.get("o", ""))
        ho = normalize(t.get("head_o", "") or t.get("o", ""))
        if s and o:
            out.append((s, hs, r, o, ho))
    return out, resp


def extract_heads_from_text_ollama(text, model=MODEL, chunk_size=2, num_predict=1024):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    triples = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if not chunk:
            continue
        t, _ = extract_heads_ollama(chunk, model=model, num_predict=num_predict)
        triples.extend(t)
    return triples


def extract_causality_llm(text, model=MODEL, chunk_size=4, num_predict=600):
    """Три каузальных канала (requires/triggers/blocks) через LLM-учителя.

    LLM понимает НЕЯВНУЮ каузальность (диалог/действия), которую regex не ловит.
    Структурный фильтр (head-noun + WEAK) отсекает абстрактные «хвосты».
    """
    import json as _json
    from cc_jepa_bench.v19_1_self_learning_parser import _head, WEAK_REQUIRES
    out = []
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size]).strip()
        if not chunk:
            continue
        prompt = ('Extract causal triples in THREE channels: "requires" (x needs resource y), '
                  '"triggers" (x causes/leads to y), "blocks" (x prevents y). '
                  'Output ONLY a JSON array of {"x":..., "c":..., "y":...}. '
                  'No other text.\n\nText: ' + chunk)
        resp = ollama_generate(prompt, model=model, num_predict=num_predict)
        m = re.search(r"\[.*\]", resp, re.DOTALL)
        if not m:
            continue
        try:
            ts = _json.loads(m.group(0))
        except _json.JSONDecodeError:
            continue
        for t in ts:
            x = _head(str(t.get("x", "")))
            c = str(t.get("c", "")).strip().lower()
            y = _head(str(t.get("y", "")))
            if c not in ("requires", "triggers", "blocks"):
                c = "requires"
            if x and y and x != y and x not in WEAK_REQUIRES and y not in WEAK_REQUIRES:
                out.append((x, c, y))
    from cc_jepa_bench.v19_1_self_learning_parser import prune_dead_ends
    return prune_dead_ends(out)


# ---------------------------------------------------------------------------
# Итерация 7 — двухступенчатая связка специализированных учителей (без обрезки JSON)
# ---------------------------------------------------------------------------

CHUNK_CHARS = 1400      # размер входного чанка (защита от обрезки JSON)
NUM_PREDICT = 600       # запас токенов на вывод, чтобы JSON не обрывался


def _chunks_by_chars(text, size=CHUNK_CHARS):
    text = re.sub(r"\s+", " ", text).strip()
    return [text[i:i + size] for i in range(0, len(text), size)]


def _parse_json_array(resp):
    """Разобрать JSON-массив из ответа (с fallback на regex-вырезку)."""
    resp = resp.strip()
    try:
        return json.loads(resp)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[.*\]", resp, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return []


def extract_causality_nuextract(text, model=MODEL_A, num_predict=NUM_PREDICT):
    """Ступень A (nuextract): массовые триплеты requires/triggers/blocks.

    nuextract — шаблонный экстрактор: заполняет JSON-шаблон каналов парами
    {x, y}. Нативный format="json" + чанки ~1400 симв. + num_predict 600 →
    JSON не обрывается. Возвращает список (x, c, y) с очищенными head-ами.
    """
    from cc_jepa_bench.v19_1_self_learning_parser import _head, WEAK_REQUIRES
    template = ('{"requires": [{"x": "", "y": ""}], '
                '"triggers": [{"x": "", "y": ""}], '
                '"blocks": [{"x": "", "y": ""}]}')
    out = []
    for chunk in _chunks_by_chars(text):
        prompt = ('Extract causal triples into the template. Output ONLY the '
                  'filled JSON template, nothing else.\n\n'
                  'Template:\n' + template + '\n\nText:\n' + chunk)
        resp = ollama_generate(prompt, model=model, num_predict=num_predict,
                               format_json=True)
        resp = resp.strip()
        try:
            d = json.loads(resp)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", resp, re.DOTALL)
            if not m:
                continue
            try:
                d = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
        for channel in ("requires", "triggers", "blocks"):
            for t in d.get(channel, []):
                if not isinstance(t, dict):
                    continue
                x = _head(str(t.get("x", "")))
                y = _head(str(t.get("y", "")))
                if x and y and x != y and x not in WEAK_REQUIRES and y not in WEAK_REQUIRES:
                    out.append((x, channel, y))
    from cc_jepa_bench.v19_1_self_learning_parser import prune_dead_ends
    return prune_dead_ends(out)


def extract_tom_phi4(text, model=MODEL_B, num_predict=NUM_PREDICT):
    """Ступень B (phi4-mini): Theory of Mind — belief персонажей (и неявная логика).

    Возвращает (world, belief): world — всегда [] (мировые факты берёт nuextract);
    belief — (agent, epi, x, c, y) из эпистемических отношений персонажей.
    """
    from cc_jepa_bench.v19_1_self_learning_parser import _head, readable_phrase
    belief = []
    for chunk in _chunks_by_chars(text):
        prompt = ('List what each character believes, expects, thinks or fears, '
                  'as JSON objects {"agent": "name", "epi": "believes|expects|'
                  'thinks|fears", "object": "short noun phrase"}. Output ONLY '
                  'a JSON array.\n\nText: ' + chunk)
        resp = ollama_generate(prompt, model=model, num_predict=num_predict,
                               format_json=True)
        parsed = _parse_json_array(resp)
        items = [parsed] if isinstance(parsed, dict) else parsed
        for t in items:
            if not isinstance(t, dict):
                continue
            agent = _head(str(t.get("agent", "")))
            epi = str(t.get("epi", "")).strip().lower()
            obj = readable_phrase(str(t.get("object", ""))) or _head(str(t.get("object", "")))
            if epi not in ("believes", "expects", "thinks", "fears"):
                epi = "believes"
            if agent and obj and agent != obj:
                belief.append((agent, epi, agent, "triggers", obj))
    return [], belief


# ---------------------------------------------------------------------------
# Итерация 8 — русскоязычная ветка (мультиязычная qwen3.5:4b), format="json"
# ---------------------------------------------------------------------------

def extract_causality_ru(text, model=None, num_predict=NUM_PREDICT):
    """3 канала для русского текста через мультиязычную модель (qwen3.5:4b)."""
    from cc_jepa_bench.v19_1_self_learning_parser import _head, WEAK_REQUIRES
    model = model or resolve_ru_model()
    out = []
    for chunk in _chunks_by_chars(text):
        prompt = ('Извлеки причинно-следственные тройки по ТРЁМ каналам: '
                  '"requires" (X требует Y), "triggers" (X приводит к Y), '
                  '"blocks" (X мешает Y). Выведи ТОЛЬКО JSON-массив из объектов '
                  '{"x": "...", "c": "...", "y": "..."}.\n\nТекст: ' + chunk)
        resp = ollama_generate(prompt, model=model, num_predict=num_predict,
                               format_json=True)
        parsed = _parse_json_array(resp)
        items = [parsed] if isinstance(parsed, dict) else parsed
        for t in items:
            if not isinstance(t, dict):
                continue
            x = _head(str(t.get("x", "")))
            c = str(t.get("c", "")).strip().lower()
            y = _head(str(t.get("y", "")))
            if c not in ("requires", "triggers", "blocks"):
                c = "triggers"
            if x and y and x != y and x not in WEAK_REQUIRES and y not in WEAK_REQUIRES:
                out.append((x, c, y))
    from cc_jepa_bench.v19_1_self_learning_parser import prune_dead_ends
    return prune_dead_ends(out)


def extract_tom_ru(text, model=None, num_predict=NUM_PREDICT):
    """ToM-belief для русского текста через мультиязычную модель (qwen3.5:4b)."""
    from cc_jepa_bench.v19_1_self_learning_parser import _head, readable_phrase
    model = model or resolve_ru_model()
    belief = []
    for chunk in _chunks_by_chars(text):
        prompt = ('Выпиши, во что верят/что думают/ожидают персонажи, как '
                  'JSON-объекты {"agent": "имя", "epi": "believes|expects|thinks|'
                  'fears", "object": "краткая фраза"}. Выведи ТОЛЬКО JSON-массив.'
                  '\n\nТекст: ' + chunk)
        resp = ollama_generate(prompt, model=model, num_predict=num_predict,
                               format_json=True)
        parsed = _parse_json_array(resp)
        items = [parsed] if isinstance(parsed, dict) else parsed
        for t in items:
            if not isinstance(t, dict):
                continue
            agent = _head(str(t.get("agent", "")))
            epi = str(t.get("epi", "")).strip().lower()
            obj = readable_phrase(str(t.get("object", ""))) or _head(str(t.get("object", "")))
            if epi not in ("believes", "expects", "thinks", "fears"):
                epi = "believes"
            if agent and obj and agent != obj:
                belief.append((agent, epi, agent, "triggers", obj))
    return [], belief


if __name__ == "__main__":
    text = ("The cat is a mammal. Mammals are animals. The cat eats fish. "
            "Fish live in water. The dog is a mammal. Dogs eat meat.")
    triples, raw = extract_heads_ollama(text)
    print(f"извлечено {len(triples)} троек:")
    for s, hs, r, o, ho in triples:
        print(f"  ({s} | {hs}) --{r}--> ({o} | {ho})")
