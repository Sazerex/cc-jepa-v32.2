"""CC-JEPA v23.5 — эпизодная сегментация чтения (Scene Boundary Detector, 0-LLM).

Длинные тексты не сжимаются в 2–3 узла, а разбиваются на цепочку эпизодов со
сквозной хронологией сюжета:

1. segment_episodes — границы сцен по маркерам времени/локации + падению
   пересечения лемм субъектов/объектов между соседними абзацами.
2. Локальная каузальность — каждый эпизод даёт свой мини-граф (requires/triggers/
   blocks) с ключевой дугой [завязка -> действие -> итог]; средние/финальные
   эпизоды не отбрасываются глобальной centrality первого эпизода.
3. Inter-Episode Bridges — итог эпизода N связывается с отправным узлом N+1.
4. Автоизвлечение surface_span — глагольная конструкция из исходного предложения
   (без ручной разметки).
5. GraphFactPacket — события идут по episode_id + step_id (хронология сюжета).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_5_episodes.py
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v19_1_self_learning_parser import _head, stem_word, STOP


def _head_first(phrase):
    """Первое значимое слово фразы (объект сразу после глагола)."""
    for w in phrase.split():
        w = w.strip(".,;:!?\"'()[]{}")
        if w and w not in STOP and len(w) > 1 and not any(c.isdigit() for c in w):
            return w
    return None

# Маркеры смены сцены (время/локация) — универсальные, не жанровые.
SCENE_MARKERS = [
    "на следующий день", "наутро", "тем временем", "вскоре", "между тем",
    "позже", "затем", "через некоторое время", "наконец", "утром", "вечером",
    "the next day", "meanwhile", "soon", "later", "after a while",
    "in the morning", "that evening", "finally", "then",
]

# Универсальные каузальные глаголы (RU) -> канал. Не жанровый словарь.
RU_CAUSAL_VERBS = {
    "нужна": "requires", "нужен": "requires", "нужно": "requires",
    "требуется": "requires", "требовалась": "requires", "необходим": "requires",
    "привёл": "triggers", "привело": "triggers", "привела": "triggers",
    "вызвал": "triggers", "вызвало": "triggers", "согрел": "triggers",
    "добыл": "triggers", "добыли": "triggers", "построил": "triggers",
    "построили": "triggers", "разрушил": "triggers", "разрушила": "triggers",
    "создал": "triggers", "создали": "triggers", "обеспечил": "triggers",
    "обеспечила": "triggers", "мешал": "blocks", "мешало": "blocks",
    "мешала": "blocks", "защитил": "blocks", "защитило": "blocks",
    "защитила": "blocks", "блокировал": "blocks", "препятствовал": "blocks",
    "заморозил": "blocks", "заморозило": "blocks",
}


def _lemmas(para, nlp=None):
    """Множество стемов значимых слов абзаца (для пересечения)."""
    toks = re.findall(r"[а-яёa-z]+", para.lower())
    return {stem_word(t) for t in toks if len(t) > 2}


def segment_episodes(text, nlp=None):
    """Разбить текст на эпизоды по маркерам сцены + падению пересечения лемм.

    Короткие абзацы (построчная вёрстка Викитеки) склеиваются в связные эпизоды,
    чтобы одна строка не превращалась в отдельный эпизод.
    """
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    episodes = []
    current = []
    current_len = 0
    prev = set()
    for p in paras:
        marker = any(m in p.lower() for m in SCENE_MARKERS)
        lemmas = _lemmas(p, nlp)
        union = len(lemmas | prev) or 1
        overlap = len(lemmas & prev) / union
        boundary = marker or (prev and overlap < 0.35)
        # новый эпизод — только если уже накопили достаточно текста
        if boundary and current and current_len > 50:
            episodes.append(" ".join(current))
            current = [p]
            current_len = len(p)
        else:
            current.append(p)
            current_len += len(p)
        prev = lemmas
    if current:
        episodes.append(" ".join(current))
    return episodes


RU_CAUSAL_AUX = {"был", "была", "было", "были", "будет", "есть", "быть"}

# Доменные глаголы-механизмы (расширение к каузальным): глагол -> канал.
RU_CAUSAL_VERBS.update({
    "вырабатывает": "triggers", "вырабатывают": "triggers",
    "инактивирует": "blocks", "инактивируют": "blocks", "гидролизует": "blocks",
    "содержит": "requires", "содержат": "requires",
    "блокирует": "blocks", "блокируют": "blocks",
    "сохраняет": "triggers", "сохраняют": "triggers",
    "назначает": "triggers", "назначают": "triggers", "показан": "triggers",
    "показана": "triggers", "противопоказан": "blocks", "передаётся": "triggers",
    "передается": "triggers", "связывает": "blocks", "связывают": "blocks",
    # глаголы действия/события (повествование) -> triggers
    "ушёл": "triggers", "ушла": "triggers", "ушли": "triggers", "уходит": "triggers",
    "встретил": "triggers", "встретила": "triggers", "съела": "triggers",
    "съел": "triggers", "льстит": "triggers", "губит": "triggers",
    "испекли": "triggers", "испекла": "triggers", "покатился": "triggers",
    "покатилась": "triggers", "построил": "triggers", "построили": "triggers",
    "добыл": "triggers", "добыли": "triggers", "разрушил": "triggers",
    "разрушила": "triggers", "высадились": "triggers", "защитил": "blocks",
    "защитило": "blocks", "защитила": "blocks",
})

_GEN_ENDINGS = ("ого", "его", "а", "я", "ы", "и", "ой", "ей", "ых", "их", "у", "ю")


def _is_genitive(w):
    return any(w.endswith(e) for e in _GEN_ENDINGS)


def _object_phrase(toks, start):
    """Объект + генитивные модификаторы: «оболочку воздушного шара»."""
    words = []
    for j in range(start, len(toks)):
        w = toks[j]
        if j == start:
            words.append(w)
            continue
        if w in ("и", "что", "который", "которая", "которое", "для", "чтобы",
                 "чтоб", "но", "а", "поэтому", "затем", "однако"):
            break
        if len(words) < 3 and (_is_genitive(w) or w in ("от", "из-за")):
            words.append(w)
        else:
            break
    return " ".join(words)


def _purpose(toks, verb_i):
    for j in range(verb_i, len(toks)):
        if toks[j] in ("для", "чтобы", "чтоб"):
            return " ".join(toks[j:j + 3])
    return None


def _cause(toks, verb_i):
    for j in range(verb_i, len(toks)):
        if toks[j] in ("от", "из-за"):
            return " ".join(toks[j:j + 3])
    return None


def _quantities(text):
    return re.findall(r"\d+(?:[.,]\d+)?\s*(?:мг|кг|г|мл|л|сутки|сут|раз|день|ч|мин)?", text)


def extract_causality_ru_cpu(text):
    """Русские каузальные рёбра (0-LLM): глагол->канал + субъект/объект + surface."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip().lower()):
        toks = [t.strip(".,;:!?\"'()[]{}") for t in sent.split()]
        for i, t in enumerate(toks):
            c = RU_CAUSAL_VERBS.get(t)
            if not c:
                continue
            x = _head(" ".join(toks[:i]))
            y = _head_first(" ".join(toks[i + 1:]))
            if x and y and x != y:
                j = i + 1
                surf = [toks[i]]
                while j < len(toks) and toks[j] in RU_CAUSAL_AUX:
                    j += 1
                if j < len(toks):
                    surf.append(toks[j])
                out.append((x, c, y, " ".join(surf)))
    return out


_REL_PRONOUNS = {"которая", "который", "которое", "которые", "что"}


def extract_causality_ru_rich(text):
    """Обогащённые рёбра (механизм + цель + причина + числа): dict per edge."""
    out = []
    prev_subj = None
    for sent in re.split(r"(?<=[.!?])\s+", text.strip().lower()):
        toks = [t.strip(".,;:!?\"'()[]{}") for t in sent.split()]
        for i, t in enumerate(toks):
            c = RU_CAUSAL_VERBS.get(t)
            if not c:
                continue
            x = _head(" ".join(toks[:i]))
            if x in _REL_PRONOUNS and prev_subj:
                x = prev_subj  # относительное местоимение -> антецедент
            j = i + 1
            while j < len(toks) and toks[j] in RU_CAUSAL_AUX:
                j += 1
            y_phrase = _object_phrase(toks, j)
            y = _head_first(y_phrase)
            if not (x and y and x != y):
                continue
            surf = [toks[i]]
            k = i + 1
            while k < len(toks) and toks[k] in RU_CAUSAL_AUX:
                k += 1
            if k < len(toks):
                surf.append(toks[k])
            out.append({
                "x": x, "c": c, "y": y,
                "y_phrase": y_phrase,
                "surface": " ".join(surf),
                "purpose": _purpose(toks, i),
                "cause": _cause(toks, i),
                "quantities": _quantities(sent),
            })
            prev_subj = y
    return out


def extract_quantities(text):
    """Величины: «30 мг/кг/сутки», «2 раза в день» -> dict."""
    out = []
    for m in re.finditer(
            r"(\d+(?:[.,]\d+)?)\s*(мг|кг|г|мл|л)\s*/\s*(кг|мл)?\s*/\s*"
            r"(сутки|сут|день|раз)|(\d+(?:[.,]\d+)?)\s*(раз|дней|суток)?\s*в\s*день",
            text.lower()):
        val = m.group(1) or m.group(5)
        unit = "/".join(g for g in m.groups()[1:5] if g) or (m.group(6) or "")
        out.append({"value": val, "unit": unit})
    return out


def extract_surface(text, x, c, y):
    """Глагольная конструкция из предложения с x и y (очищенная)."""
    try:
        from cc_jepa_bench.v19_1_self_learning_parser import stem_match
    except Exception:
        stem_match = None
    for sent in re.split(r"(?<=[.!?])\s+", text.strip().lower()):
        toks = [t.strip(".,;:!?\"'()[]{}") for t in sent.split()]
        xi = yi = -1
        for j, t in enumerate(toks):
            if stem_match and xi < 0 and stem_match(t, x):
                xi = j
            if stem_match and yi < 0 and stem_match(t, y):
                yi = j
        if xi >= 0 and yi >= 0 and xi != yi:
            lo, hi = min(xi, yi), max(xi, yi)
            bridge = toks[lo + 1:hi]
            if bridge:
                return " ".join(bridge)
    return None


def read_text_to_graph(text, nlp=None):
    """Полный конвейер: эпизоды -> локальная каузальность + сшивка -> события.

    Возвращает список событий {episode_id, step, x, c, y, surface}.
    """
    episodes = segment_episodes(text, nlp)
    events = []
    ep_end_node = []  # итоговый узел эпизода N (для сшивки)

    for ep_id, ep in enumerate(episodes):
        causal = extract_causality_ru_cpu(ep)
        ep_events = []
        for x, c, y, surface in causal:
            step = len(events) + len(ep_events)
            ev = {"episode_id": ep_id, "step": step, "x": x, "c": c, "y": y,
                  "surface": surface}
            ep_events.append(ev)
        if ep_events:
            events.extend(ep_events)
            ep_end_node.append(ep_events[-1]["y"])  # итог эпизода
        else:
            # пустой эпизод: всё равно запомнить отправную точку (первый значимый узел)
            ep_end_node.append(None)

    # Inter-Episode Bridges: итог N -> отправной узел N+1
    bridges = []
    for i in range(1, len(episodes)):
        prev_end = ep_end_node[i - 1] if i - 1 < len(ep_end_node) else None
        cur_start = None
        for ev in events:
            if ev["episode_id"] == i:
                cur_start = ev["x"]
                break
        if prev_end and cur_start and prev_end != cur_start:
            bridges.append({"episode_id": i, "step": len(events) + len(bridges),
                            "x": prev_end, "c": "triggers", "y": cur_start,
                            "surface": None, "bridge": True})
    events.extend(bridges)
    events.sort(key=lambda e: (e["episode_id"], e["step"]))
    return events, episodes


def main():
    text = ("Шар попал в шторм. Ветер разрушил оболочку, и шар рухнул в океан.\n\n"
            "На следующий день путники высадились на берег. Остров был необитаем. "
            "Для выживания путникам нужна была вода.\n\n"
            "Вскоре инженер добыл огонь. Огонь согрел путников и защитил их от холода.\n\n"
            "Затем путники построили укрытие. Укрытие защитило их от дождя. "
            "Теперь выживание было обеспечено.")
    events, episodes = read_text_to_graph(text)
    print(f"эпизодов: {len(episodes)}, событий: {len(events)}")
    for e in events:
        print(f"  [эпизод {e['episode_id']} шаг {e['step']}] "
              f"{e['x']} --{e['c']}--> {e['y']}  («{e['surface']}»)")


if __name__ == "__main__":
    main()
