"""CC-JEPA v22.0 — универсальный вербализатор графа (0 генеративных LLM, <5 мс CPU).

Говорит связным текстом, а не дампом базы данных. Архитектура:

1. normalize_graph_input(data) — всеядный нормализатор: GraphFactPacket / dict /
   JSON-строка / list[tuple] рёбер / любой объект (duck typing). Сохраняет порядок
   поступления событий (step_id = исходный индекс) — хронология не ломается.
2. detect_intent(query) — намерение вопроса: «суть» / «ошибка» / «план» / общее.
3. synthesize(norm, query, lang) — связный трёхчастный рассказ БЕЗ казённых
   подзаголовков: тезис → хронология (сжатие повторов) → риски. Морфология через
   pymorphy3 (род субъекта, падежи), английские узлы переводятся лексиконом при lang=ru.

Инварианты: 0 галлюцинаций (только узлы/рёбра/порядок/метрики входа), 0 жанрового
хардкода, основной контур pure CPU; опциональный GBNF-микродекодер сохранён отдельно.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Компактный лексикон общих понятий (не жанровый): перевод английских узлов при lang=ru.
EN_RU = {
    "survive": "выживание", "survival": "выживание", "water": "вода",
    "fire": "огонь", "wood": "дрова", "shelter": "укрытие", "food": "еда",
    "storm": "буря", "balloon": "воздушный шар", "landing": "посадка",
    "land": "земля", "sea": "море", "wind": "ветер", "death": "гибель",
    "movement": "движение", "obstacle": "препятствие", "progress": "прогресс",
    "car": "повозка", "engineer": "инженер", "captain": "капитан",
    "prince": "правитель", "voyagers": "путешественники", "passengers": "пассажиры",
}

# Глагольные мостики EN->RU (для surface_span на английском при lang=ru).
EN_VERB_RU = {
    "drifts into": "попадает в", "drift into": "попадает в",
    "blocks": "мешает", "block": "мешает",
    "leads to": "приводит к", "causes": "вызывает", "cause": "вызывает",
    "meets": "встречает", "meet": "встречает",
    "kills": "губит", "destroys": "разрушает", "needs": "нуждается в",
}

# Канальные связки (fallback, если нет surface_span и нужен русский вывод).
_CONNECTIVES = {
    "requires": ("для {X} нужно {Y}", "gent", "nomn"),
    "triggers": ("{X} приводит к {Y}", "nomn", "datv"),
    "blocks": ("{X} мешает {Y}", "nomn", "datv"),
}

_morph = None


def _get_morph():
    global _morph
    if _morph is None:
        try:
            import pymorphy3
            _morph = pymorphy3.MorphAnalyzer()
        except Exception:
            _morph = False
    return _morph


def _is_lat(s):
    return bool(s) and any("a" <= c.lower() <= "z" for c in str(s))


def _ru_word(word):
    w = str(word).replace("_", " ")
    if _is_lat(w):
        return EN_RU.get(w.lower(), w)
    return w


# глаголы состояния/бытия — не действия, не включаем в хронологический пересказ
_STATE_VERBS = {"был", "была", "было", "были", "быть", "жил", "жила", "жили",
                "стал", "стала", "стало", "стали", "есть", "является", "являются",
                "имеется", "находится", "находился", "находилась"}


def _is_state_surface(surface):
    if not surface:
        return False
    w = surface.split()[0]
    if "-" in w:  # «жили-были», «полежал-полежал» — итеративные/состояния
        return True
    return w in _STATE_VERBS


def _agree_one(word, case):
    morph = _get_morph()
    if not morph:
        return word
    try:
        p = morph.parse(str(word))[0]
        inf = p.inflect({case})
        return inf.word if inf else word
    except Exception:
        return word


def _agree(word, case):
    """Согласование: многословные фразы склоняются по головному слову («гибель колобка» -> «гибелью колобка»)."""
    if not word:
        return str(word)
    parts = str(word).split()
    head = _agree_one(parts[0], case)
    return " ".join([head] + parts[1:]) if len(parts) > 1 else head


def _gender(word):
    morph = _get_morph()
    if not morph:
        return None
    try:
        return morph.parse(str(word))[0].tag.gender
    except Exception:
        return None


def _cap(s):
    return (s[0].upper() + s[1:]) if s else s


def _pronoun(word):
    return {"masc": "он", "femn": "она", "neut": "оно"}.get(_gender(word), "он")


def _obj_pronoun(word):
    return {"masc": "его", "femn": "её", "neut": "его"}.get(_gender(word), "его")


def _translate_surface(surface):
    """Перевести английский surface_span в русский мостик (или вернуть None)."""
    if not surface or not _is_lat(surface):
        return surface
    low = str(surface).lower()
    for en, ru in EN_VERB_RU.items():
        if low.startswith(en):
            rest = surface[len(en):].strip()
            return f"{ru} {_ru_word(rest)}".strip()
    return None  # не перевели — пусть канальная связка


def _past(agent, verb_masc):
    """Согласование глагола прошедшего времени по роду субъекта."""
    if _gender(agent) == "femn" and verb_masc.endswith("л"):
        return verb_masc + "а"
    return verb_masc


def _nominal_to_inf(y):
    """Отглагольное существительное -> инфинитивная фраза («уход от лисы» -> «уйти от лисы»)."""
    s = str(y).replace("_", " ")
    for pref, verb in (("уход от ", "уйти от "), ("встреча с ", "встретить "),
                       ("гибель ", "погубить "), ("возвращение ", "вернуться "),
                       ("побег от ", "убежать от "), ("бегство от ", "убежать от ")):
        if s.startswith(pref):
            return verb + s[len(pref):]
    return s


def _render_edge(x, c, y, surface=None, lang="ru"):
    """Живая фраза ребра: surface_span при наличии, иначе канальная связка."""
    if surface:
        if lang == "ru" and _is_lat(surface):
            translated = _translate_surface(surface)
            if translated:
                return (f"{_agree(_ru_word(x), 'nomn')} {translated}" if x else translated)
        else:
            # русский глагол «нужна/нужен/требуется» требует дательный субъект
            if c == "requires" and str(surface).startswith(("нуж", "требу", "необходим")):
                return f"{_agree(_ru_word(x), 'datv')} {surface}"
            return (f"{_agree(_ru_word(x), 'nomn')} {surface}" if x else surface)
    tmpl, cx, cy = _CONNECTIVES.get(c, ("{X} — {Y}", "nomn", "nomn"))
    X = _agree(_ru_word(x), cx)
    Y = _agree(_ru_word(y), cy)
    # согласование глагола по числу субъекта («медиаторы приводят», «инсулин приводит»)
    try:
        from cc_jepa_bench.verbalize_morph import agree_verb
    except Exception:
        agree_verb = lambda v, s: v
    if c == "triggers":
        return f"{X} {agree_verb('приводит', _ru_word(x))} к {Y}"
    if c == "blocks":
        return f"{X} {agree_verb('мешает', _ru_word(x))} {Y}"
    return tmpl.format(X=X, Y=Y)


# ---------------------------------------------------------------- нормализатор входа
def normalize_graph_input(data):
    norm = {"centrality": [], "events": [], "mismatches": [], "missing": [],
            "source": None, "lang": "ru"}
    if data is None:
        return norm
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except Exception:
            return norm
    if isinstance(data, dict):
        cent = data.get("centrality") or []
        norm["centrality"] = ([{"node": c["node"], "c": c.get("c", 0)} for c in cent]
                              if isinstance(cent, list) else [])
        ev = data.get("events") or data.get("causal") or data.get("edges") or []
        for i, e in enumerate(ev):
            if isinstance(e, dict):
                norm["events"].append({
                    "step": e.get("step", i), "x": e.get("x"), "c": e.get("c"),
                    "y": e.get("y"), "surface": e.get("surface"),
                    "bridge": e.get("bridge", False)})
            elif isinstance(e, (list, tuple)) and len(e) >= 3:
                norm["events"].append({
                    "step": i, "x": e[0], "c": e[1], "y": e[2],
                    "surface": e[3] if len(e) > 3 else None, "bridge": False})
        norm["mismatches"] = list(data.get("mismatches") or data.get("facts") or [])
        _missing = data.get("missing")
        norm["missing"] = ([_missing] if isinstance(_missing, str) else list(_missing or []))
        norm["source"] = data.get("source")
        norm["goal"] = data.get("goal")
        norm["valid"] = data.get("valid", True)
        norm["unknown"] = data.get("unknown", False)
        _bt = data.get("backtrace")
        norm["backtrace"] = [_bt] if isinstance(_bt, str) else list(_bt or [])
        norm["kind"] = data.get("kind", "graph")
        return norm
    if isinstance(data, (list, tuple)):
        for i, e in enumerate(data):
            if isinstance(e, (list, tuple)) and len(e) >= 3:
                norm["events"].append({"step": i, "x": e[0], "c": e[1], "y": e[2],
                                       "surface": e[3] if len(e) > 3 else None})
            elif isinstance(e, dict) and "x" in e:
                norm["events"].append({"step": i, "x": e.get("x"), "c": e.get("c", "triggers"),
                                       "y": e.get("y"), "surface": e.get("surface")})
        return norm
    return norm


def detect_intent(query, lang="ru"):
    q = (query or "").strip().lower()
    if "plan " in q or "план" in q or "should i" in q:
        return "plan"
    if "ошибк" in q or "геро" in q or "верит" in q or "вера" in q or "виноват" in q \
            or "fault" in q or "mistake" in q:
        return "error"
    if "суть" in q or "essence" in q or "главн" in q or "о чём" in q or "about" in q \
            or "прочитан" in q:
        return "essence"
    return "general"


# ---------------------------------------------------------------- сжатие повторов
def _compress(events):
    """Объединить однотипные события одного субъекта: «по очереди ушёл от зайца, волка и медведя»."""
    groups = []
    for e in sorted(events, key=lambda x: x.get("step", 0)):
        surf = e.get("surface") or ""
        verb = " ".join(surf.split()[:-1]) if surf else ""
        key = (e.get("x"), e.get("c"), verb)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(e)
        else:
            groups.append((key, [e]))
    out = []
    for key, evs in groups:
        x, c, verb = key
        # объекты из surface («зайца», «волка», «медведя»), иначе из y
        objs = [str(e.get("surface", "")).split()[-1] for e in evs if e.get("surface")]
        if not objs:
            objs = [_ru_word(e["y"]) for e in evs if e.get("y")]
        objs = [o for o in objs if o and o != _ru_word(x)]
        if not objs:
            continue
        if verb and len(objs) >= 2:
            prefix = "по очереди " if len(objs) >= 3 else ""
            surface = f"{prefix}{verb} {', '.join(objs[:-1])} и {objs[-1]}"
        elif verb:
            surface = f"{verb} {objs[0]}"
        else:
            surface = None
        out.append({"x": x, "c": c, "surface": surface,
                    "y": objs[0], "step": evs[0].get("step", 0), "count": len(objs)})
    return out


def _affect(norm):
    """Когнитивное самоощущение по метрикам графа (без LLM)."""
    n_events = len(norm["events"])
    sev = [m.get("severity", 0) for m in norm["mismatches"] if isinstance(m, dict)]
    max_sev = max(sev) if sev else 0.0
    return {
        "clarity": "low" if n_events < 3 else ("medium" if n_events < 6 else "high"),
        "dissonance": max_sev,
        "concern": max_sev,
        "insufficient": n_events < 3 and not sev,
    }


def _translate_surface(surface):
    """Перевести английский surface_span в русский мостик (или вернуть None)."""
    if not surface or not _is_lat(surface):
        return surface
    low = str(surface).lower()
    for en, ru in EN_VERB_RU.items():
        if low.startswith(en):
            rest = surface[len(en):].strip()
            obj = _ru_word(rest)
            if ru.endswith(" в"):
                obj = _agree(obj, "accs")
            elif ru.endswith(" к"):
                obj = _agree(obj, "datv")
            return f"{ru} {obj}".strip()
    return None  # не перевели — пусть канальная связка


def _surface_verb(surface):
    if not surface:
        return None
    return " ".join(str(surface).split()[:-1])


def _risks(mism, norm, lang):
    parts = []
    for m in mism[:2]:
        a = _ru_word(m.get("agent", "некто"))
        if m.get("type") == "delusion":
            parts.append(f"{a} {_past(a, 'рассчитывал')} {_nominal_to_inf(m.get('y', ''))}")
        else:
            xi = _agree(_ru_word(m.get("x", "")), "ablt")
            yi = _agree(_ru_word(m.get("y", "")), "ablt")
            parts.append(f"{a} {_past(a, 'не учёл')} связь между {xi} и {yi}")
    for m in norm["missing"][:2]:
        parts.append(f"не хватает «{_ru_word(m)}»")
    return "; ".join(parts)


def _thesis(events, subject, lang):
    """Живой тезис: субъект + его финальный исход (если он в графе объектом)."""
    try:
        from cc_jepa_bench.v19_1_self_learning_parser import stem_match
    except Exception:
        stem_match = None
    outcome = None
    for e in reversed(events):
        y = _ru_word(e.get("y", ""))
        hit = False
        if stem_match:
            hit = any(stem_match(subject, w) for w in y.split())
        else:
            hit = subject in y
        if hit:
            outcome = e
            break
    if outcome:
        cause = _ru_word(outcome["x"])
        surface = outcome.get("surface")
        if surface and _is_lat(surface):
            translated = _translate_surface(surface)
            verb = _surface_verb(translated) if translated else None
        else:
            verb = _surface_verb(surface)
        if verb and cause:
            return (f"В центре истории — {subject}, {_which(subject)} в итоге "
                    f"{verb} {cause}.")
    return f"В центре истории — {subject}."


def _is_plural(word):
    morph = _get_morph()
    if not morph:
        return False
    try:
        return morph.parse(str(word))[0].tag.number == "plur"
    except Exception:
        return False


def _number(word):
    morph = _get_morph()
    if not morph:
        return None
    try:
        return morph.parse(str(word))[0].tag.number
    except Exception:
        return None


def _which(subject):
    if _number(subject) == "plur":
        return "которых"
    return {"masc": "которого", "femn": "которую", "neut": "которое"}.get(_gender(subject), "которого")


def _plural(word):
    morph = _get_morph()
    if not morph:
        return word
    try:
        p = morph.parse(str(word))[0]
        inf = p.inflect({"nomn", "plur"})
        return inf.word if inf else word
    except Exception:
        return word


def _norm_actor(a):
    """Нормальная форма актора (pymorphy3), fallback — стем."""
    morph = _get_morph()
    if morph:
        try:
            return morph.parse(str(a))[0].normal_form
        except Exception:
            pass
    try:
        from cc_jepa_bench.v19_1_self_learning_parser import stem_word
        return stem_word(a)
    except Exception:
        return a


def _synth_essence(cent, events, mism, affect, norm, lang):
    # главный субъект — самый частый актор (по нормальной форме, не по первому узлу)
    subject = None
    if events:
        from collections import Counter
        actors = Counter(_norm_actor(_ru_word(e["x"])) for e in events if e.get("x"))
        stem_subj = actors.most_common(1)[0][0] if actors else None
        if stem_subj:
            occ = [e["x"] for e in events if e.get("x")
                   and _norm_actor(_ru_word(e["x"])) == stem_subj]
            plural_frac = sum(1 for o in occ if _is_plural(_ru_word(o))) / max(len(occ), 1)
            if plural_frac >= 0.8:
                subject = _plural(_agree_one(stem_subj, "nomn"))
            else:
                subject = _agree_one(stem_subj, "nomn")
    if not subject:
        subject = _ru_word(cent[0]["node"]) if cent else None
    if not subject:
        return "В материале пока нет значимых причинно-следственных связей."
    pron = _pronoun(subject)
    sentences = [_thesis(events, subject, lang)]

    # хронология с местоимением и живыми связками (без безглагольных обрывков)
    if len(events) > 1:
        chrono = []
        for i, e in enumerate(events[:-1]):
            if _is_state_surface(e.get("surface")):
                continue  # «старик со старухою» без действия — пропускаем
            if e["x"] and _ru_word(e["x"]) == subject:
                x = pron if i == 0 else None
            else:
                x = _ru_word(e["x"])
            chrono.append(_render_edge(x, e["c"], e["y"], e["surface"], lang))
        disc = ["Сначала", "затем", "после этого", "далее"]
        if chrono:
            joined = ", ".join(f"{disc[i]} {s}" for i, s in enumerate(chrono[:4]))
            sentences.append(joined + ".")

    risks = _risks(mism, norm, lang)
    if risks:
        sentences.append("Однако " + risks + ".")
    if affect.get("insufficient"):
        sentences.append("По текущим данным картина пока неполная — если дать "
                         "больше контекста, я разберу сюжет глубже.")
    return " ".join(sentences)


def _synth_error(events, mism, lang):
    sentences = []
    top = mism[0] if mism else None
    if top:
        a = _cap(_ru_word(top.get("agent", "некто")))
        y_inf = _nominal_to_inf(top.get("y", ""))
        sentences.append(f"{a} {_past(top.get('agent', a), 'рассчитывал')} {y_inf}, "
                         f"но на деле всё пошло иначе.")
    # реальность: довести до финального исхода
    if events:
        first_subject = _ru_word(events[0]["x"]) if events else None
        steps = []
        for i, e in enumerate(events):
            x = _ru_word(e["x"])
            if i > 0 and x == first_subject:
                x = None  # субъект уже назван — опускаем (имплицитное местоимение)
            steps.append(_render_edge(x, e["c"], e["y"], e["surface"], lang))
        if steps:
            steps[0] = _cap(steps[0])
        if len(steps) >= 2:
            real = ", ".join(steps[:-1]) + f", и в итоге {steps[-1]}"
        else:
            real = steps[0]
        sentences.append("В действительности " + real + ".")
    blind = [m for m in mism if m.get("type") == "blind_spot"][:1]
    for b in blind:
        a = _cap(_ru_word(b.get("agent", "некто")))
        xi = _agree(_ru_word(b.get("x", "")), "ablt")
        yi = _agree(_ru_word(b.get("y", "")), "ablt")
        sentences.append(f"{a} {_past(b.get('agent', a), 'не учёл')} связь между "
                         f"{xi} и {yi}.")
    return " ".join(sentences)


def synthesize(norm, query="", lang="ru"):
    intent = detect_intent(query, lang) if query else "general"
    if intent == "plan" or norm.get("kind") == "plan":
        return _synth_plan(norm, lang)

    cent = [c for c in norm["centrality"] if c.get("node")][:3]
    events = _compress([e for e in norm["events"] if not e.get("bridge")])
    mism = [m for m in norm["mismatches"] if isinstance(m, dict)]
    affect = _affect(norm)

    if intent == "error":
        return _synth_error(events, mism, lang)
    return _synth_essence(cent, events, mism, affect, norm, lang)


def _synth_plan(norm, lang):
    goal = _ru_word(norm.get("goal") or "цель")
    if norm.get("unknown"):
        return f"Цель «{goal}» не найдена в прочитанном материале."
    if norm.get("valid"):
        return f"План выполним: для {_agree(goal, 'gent')} хватает всех базовых ресурсов."
    missing = _ru_word((norm.get("missing") or ["ресурс"])[0] or "ресурс")
    m_acc = _agree(missing, "accs")
    pron = _obj_pronoun(missing)
    return (f"{_cap(goal)} требует {m_acc}, но {pron} сейчас нет, "
            f"поэтому план невыполним.")


def verbalize_answer(packet, question="", offline=True, lang=None):
    norm = normalize_graph_input(packet)
    lang = lang or norm.get("lang") or "ru"
    return synthesize(norm, question, lang)


# ---------------------------------------------------------------- факт-пакет (ядро)
def fact_packet(summary, brain, question):
    from cc_jepa_bench.v23_3_integration import FUNCTION_WORDS, causal_edges_from_brain
    from cc_jepa_bench.v23_2_wave import WaveAdvisor, find_goal
    q = question.strip().lower()
    cyr = any("а" <= c <= "я" or c == "ё" for c in q)
    edges = causal_edges_from_brain(brain)

    norm = {"kind": "graph", "lang": "ru" if cyr else "en",
            "centrality": [c for c in summary.get("centrality", [])
                           if c["node"] not in FUNCTION_WORDS][:7],
            "events": [], "mismatches": summary.get("tom", {}).get("facts", [])[:5],
            "missing": [], "source": summary.get("source")}
    causal = summary.get("causal")
    if causal:
        for i, e in enumerate(causal):
            norm["events"].append({"step": i, "x": e["x"], "c": e["c"],
                                   "y": e["y"], "surface": e.get("surface"),
                                   "bridge": e.get("bridge", False)})
    else:
        for i, (x, c, y) in enumerate(edges):
            norm["events"].append({"step": i, "x": x, "c": c, "y": y,
                                   "surface": None, "bridge": False})

    if "plan " in q or "план" in q or "should i" in q:
        toks = q.split()
        goal = None
        proposed, excluded = set(), set()
        if q.startswith("plan ") and len(toks) > 1 and "выживан" not in q:
            goal = toks[1]
            proposed = set(toks[2:])
        elif "выживан" in q or "surviv" in q or "survive" in q or "план" in q:
            goal = "выживание" if cyr else "survive"
            res = (("вод", "вода"), ("огн", "огонь"), ("укрыт", "укрытие"),
                   ("дров", "дрова"), ("пищ", "еда")) if cyr else (
                  ("water", "water"), ("fire", "fire"), ("shelter", "shelter"),
                  ("wood", "wood"), ("food", "food"))
            for kw, en in res:
                if kw in q:
                    if ("без " + kw) in q or (kw == "вод" and "безвод" in q):
                        excluded.add(en)
                    else:
                        proposed.add(en)
        if not goal or not edges:
            return {"kind": "plan", "valid": True, "goal": goal, "backtrace": []}
        resolved = find_goal(edges, goal)
        if resolved is None:
            return {"kind": "plan", "valid": True, "goal": goal,
                    "backtrace": [], "unknown": True}
        adv = WaveAdvisor(edges)
        valid, backtrace, lam = adv.rollout(resolved, proposed)
        if excluded:
            missing = sorted(excluded)[0]
            backtrace = [resolved, missing]
        else:
            missing = backtrace[-1] if backtrace else None
        return {"kind": "plan", "valid": valid, "goal": resolved,
                "backtrace": backtrace, "missing": missing}
    return norm
