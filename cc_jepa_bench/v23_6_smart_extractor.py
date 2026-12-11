"""CC-JEPA v23.6 — структурно-умный самообучающийся экстрактор (0-LLM, CPU).

4 механизма понимания текста вместо ручных словарей глаголов:

1. Case-Frame Extraction: канал определяется падежами/предлогами зависимых слов
   (pymorphy3), а не списком глаголов:
     * VERB + Винительный -> прямое воздействие (triggers);
     * VERB + «от/из» + Родительный -> защита/уход от угрозы (blocks);
     * «без» + Родительный -> дефицит (requires);  «не» + VERB -> блокировка (blocks);
     * «чтобы/для/ради» -> цель (goal).
2. Entity State Tracker: таблица состояний сущностей (exists/absent/threatened/safe);
   смена состояния = каузальное событие независимо от глагола.
3. Distributional Bootstrapping: незнакомый глагол классифицируется по исходу
   (исчезновение объекта -> разрушение, появление/рост валентности -> созидание).
4. Coreference Resolver: местоимения («он/она/они/его/её/их») связываются с ближайшим
   антецедентом того же рода/числа.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v23_6_smart_extractor.py
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import pymorphy3
    _morph = pymorphy3.MorphAnalyzer()
except Exception:  # noqa: BLE001
    _morph = None

VERB_POS = ("VERB", "INFN", "GRND", "PRTF")
PREP_ABL = ("от", "из", "из-за", "против")
PREP_GOAL = ("чтобы", "чтоб", "для", "ради")
# навигация/шапка Викитеки и служебные токены (не текст)
NAV_TOKENS = ("←", "→", "см.", "см", "также", "одноимённые", "данные", "страницы",
              "№", "аудио", "версия", "источник")

_HEADER_MARKERS = ("←", "→", "см.", "см. также", "из сборника", "материал из викитеки",
                   "категория", "одноимённые", "связанные правки", "версия", "источник",
                   "скрыть", "показать", "лицензия", "взято из", "викитека",
                   "википедия", "свободн", "текст доступен", "редактирова", "источники",
                   "данные", "одноимённые страницы")

# Глаголы речи/коммуникации — не physical creation/destruction, а маркер диалога.
SPEECH_VERBS = {"говорить", "сказать", "спросить", "ответить", "отвечать", "петь",
                "спеть", "промолвить", "кричать", "крикнуть", "шептать", "шепнуть",
                "рассказать", "рассказывать", "запеть", "пропеть"}

_RU_NLP = None


def load_ru_nlp():
    """Лёгкий CPU-парсер зависимостей (ru_core_news_sm); None при отсутствии."""
    global _RU_NLP
    if _RU_NLP is None:
        try:
            import spacy
            _RU_NLP = spacy.load("ru_core_news_sm")
        except Exception:
            try:
                import spacy.cli
                spacy.cli.download("ru_core_news_sm")
                import spacy
                _RU_NLP = spacy.load("ru_core_news_sm")
            except Exception:
                _RU_NLP = False
    return _RU_NLP or None


# Бытийные/связочные глаголы — экспозиция («жил-был старик со старухою»), не событие.
EXPOSITION_LEMMAS = {"жить", "быть", "стать", "находиться", "иметься", "являться"}

# Универсальные предикаты подавления/запрета/снижения -> blocks.
BLOCKS_LEMMAS = {"подавлять", "угнетать", "снижать", "тормозить", "препятствовать",
                 "предотвращать", "запрещать", "ингибировать", "блокировать",
                 "противопоказать", "подавить", "угнести", "снизить", "затормозить"}

# Универсальные предикаты условия/зависимости -> requires.
REQUIRES_LEMMAS = {"зависеть", "требоваться", "обусловливать", "обусловить",
                   "нуждаться", "потребоваться", "понадобиться"}

# Качественный тренд (QPT Форбуса): снижает/уменьшает -> -1, повышает/усиливает -> +1.
TREND_DOWN_LEMMAS = {"снижать", "уменьшать", "ослаблять", "снизить", "уменьшить",
                     "ослабить", "понижать", "понизить", "угнетать", "угнести"}
TREND_UP_LEMMAS = {"повышать", "увеличивать", "усиливать", "повысить", "увеличить",
                   "усилить", "поднимать", "поднять", "стимулировать"}


def _trend_of(lemma):
    if lemma in TREND_DOWN_LEMMAS:
        return -1
    if lemma in TREND_UP_LEMMAS:
        return 1
    return 0


def _condition_of(text):
    m = re.search(r"при\s+(?:условии\s+)?([а-яё]+(?:\s+[а-яё]+){0,2})", text.lower())
    return m.group(1).strip() if m else None


def extract_causality_ud(text, nlp=None):
    """Извлечение по синтаксическим ролям (nsubj / obj / iobj / obl).

    Субъект — строго nsubj/nsubj:pass, объект — obj/iobj/obl. Глаголы речи помечаются
    как «communication»; бытийные глаголы (экспозиция) регистрируются, но не дают
    событий. Fallback на case-frame при отсутствии модели.
    """
    nlp = nlp or load_ru_nlp()
    if not nlp:
        return extract_causality_caseframe(text)
    out = []
    try:
        doc = nlp(text)
    except Exception:
        return extract_causality_caseframe(text)
    for sent in doc.sents:
        for token in sent:
            if token.pos_ != "VERB":
                continue
            lemma = token.lemma_.lower()
            subj = next((c.text for c in token.children
                         if c.dep_ in ("nsubj", "nsubj:pass")), None)
            obj = next((c.text for c in token.children
                        if c.dep_ in ("obj", "iobj", "obl")), None)
            if lemma in EXPOSITION_LEMMAS:
                # экспозиция («жил-был старик со старухою»): актор, но не событие
                continue
            if not subj or not obj:
                continue
            c = "communication" if lemma in SPEECH_VERBS else _channel_ud(token, obj)
            out.append({"x": subj.lower(), "c": c, "y": obj.lower(),
                        "surface": f"{token.text} {obj}", "goal": False,
                        "trend": _trend_of(lemma),
                        "condition": _condition_of(sent.text)})
    return out


def _head_first(phrase):
    """Первое значимое слово фразы (для головы онтологического узла)."""
    for w in phrase.split():
        w = w.strip(".,;:!?\"'()[]{}")
        if w and len(w) > 1 and not any(c.isdigit() for c in w):
            return w
    return None


ONTOLOGY_PATTERNS = [
    (r"(.+?)\s+[-—]?\s*это\s+(.+)", "is_a"),
    (r"(.+?)\s+является\s+(.+)", "is_a"),
    (r"(.+?)\s+относится к\s+(.+)", "is_a"),
    (r"(.+?)\s+входит в\s+(.+)", "part_of"),
    (r"(.+?)\s+является частью\s+(.+)", "part_of"),
    (r"(.+?)\s+находится в\s+(.+)", "located_at"),
    (r"(.+?)\s+расположен[ао]? в\s+(.+)", "located_at"),
    (r"(.+?)\s+используется для\s+(.+)", "used_for"),
    (r"(.+?)\s+служит для\s+(.+)", "used_for"),
    (r"(.+?)\s+для достижения\s+(.+)", "motivated_by"),
]


def extract_ontology(text):
    """Структурные каналы (is_a/part_of/located_at/used_for/motivated_by) по маркерам."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip().lower()):
        for pat, c in ONTOLOGY_PATTERNS:
            m = re.search(pat, sent)
            if m:
                x = _head_first(m.group(1))
                y = _head_first(m.group(2))
                if x and y and x != y:
                    out.append((x, c, y))
                break
    return out


def _verb_lemmas(token):
    """Леммы глагола: spaCy + pymorphy3 (normal_form) — обе сверяем со словарями."""
    lemmas = {token.lemma_.lower()}
    try:
        import pymorphy3
        lemmas.add(pymorphy3.MorphAnalyzer().parse(token.text)[0].normal_form)
    except Exception:
        pass
    return lemmas


def _channel_ud(verb_token, obj):
    """Канал по зависимым + лексико-грамматическим маркерам (универсальным)."""
    lemmas = _verb_lemmas(verb_token)
    if any(l in BLOCKS_LEMMAS for l in lemmas):
        return "blocks"
    if any(l in REQUIRES_LEMMAS for l in lemmas):
        return "requires"
    for child in verb_token.children:
        if child.text in PREP_ABL and child.dep_ == "case":
            return "blocks"
        if child.text == "без" and child.dep_ == "case":
            return "requires"
    return "triggers"


def clean_text(text):
    """Удалить служебную шапку/навигацию и хвост (Викитека и т.п.) перед чтением."""
    lines = text.split("\n")
    start = 0
    for i, ln in enumerate(lines):
        s = ln.strip().lower()
        # проза: строка с пунктуацией конца предложения и достаточной длиной,
        # без навигационных маркеров
        is_prose = (len(s) > 30 and any(p in s for p in (".", "!", "?", "—", ":"))
                    and not any(m in s for m in _HEADER_MARKERS))
        if is_prose:
            start = i
            break
    body = "\n".join(lines[start:])
    for m in ("лицензия", "категория:", "источник:", "взято из", "примечания",
              "см. также", "связанные правки"):
        idx = body.lower().find(m)
        if idx > 0:
            body = body[:idx]
    return body.strip()


def _tag(word):
    if not _morph:
        return None
    try:
        return _morph.parse(word)[0].tag
    except Exception:
        return None


def _is_noun(word):
    t = _tag(word)
    return t is not None and str(t.POS) in ("NOUN", "NPRO")


def _is_nominative(word):
    """Может ли слово стоять в именительном падеже (учёт омонимии nomn/accs)."""
    if not _morph or not _is_noun(word):
        return False
    try:
        return any(str(p.tag.case) == "nomn" for p in _morph.parse(word))
    except Exception:
        return False


class CoreferenceResolver:
    """Связывает местоимения с ближайшим антецедентом того же рода/числа."""

    PRONOUNS = {"он": ("masc", "sing"), "она": ("femn", "sing"), "оно": ("neut", "sing"),
                "они": (None, "plur"), "его": ("masc", "sing"), "её": ("femn", "sing"),
                "их": (None, "plur")}

    def __init__(self):
        self.antecedents = []  # (entity, gender, number)

    def resolve(self, word):
        if word not in self.PRONOUNS:
            return None
        g, n = self.PRONOUNS[word]
        for ent, eg, en in reversed(self.antecedents):
            if (g is None or eg == g) and (n is None or en == n):
                return ent
        return None

    def remember(self, entity):
        t = _tag(entity)
        if t is not None and _is_noun(entity):
            self.antecedents.append((entity, str(t.gender), str(t.number)))


class SemanticBootstrapper:
    """Самообучение глаголов: семя-корни + дистрибуция (разрушение vs созидание)."""

    SEED_DESTRUCTION = ("разруш", "съел", "убил", "сжёг", "сломал", "уничтож",
                        "разбил", "потопил", "губит", "погиб")
    SEED_CREATION = ("добыл", "построил", "создал", "нашёл", "сделал", "испёк",
                     "испек", "согрел", "защитил", "спас", "помог")

    def __init__(self):
        self.verb_classes = {}         # verb -> итоговый класс (большинство)
        self.verb_class_counts = defaultdict(Counter)  # verb -> {class: count}

    def classify(self, verb):
        if any(verb.startswith(r) for r in self.SEED_DESTRUCTION):
            return "destruction"
        if any(verb.startswith(r) for r in self.SEED_CREATION):
            return "creation"
        return None  # незнакомый — учить по дистрибуции

    def learn_from_outcome(self, verb, outcome):
        cls = self.classify(verb)
        if cls is None:
            cls = {"destroyed": "destruction", "absent": "destruction",
                   "lost": "destruction", "created": "creation",
                   "appeared": "creation", "saved": "creation",
                   "exists": "creation"}.get(outcome)
        if cls:
            self.verb_class_counts[verb][cls] += 1
            # уверенность растёт с повторением: класс = большинство подтверждений
            self.verb_classes[verb] = self.verb_class_counts[verb].most_common(1)[0][0]
        return cls


class EntityStateTracker:
    """Состояния сущностей; смена состояния = каузальное событие."""

    def __init__(self):
        self.states = {}

    def set(self, entity, state):
        old = self.states.get(entity)
        self.states[entity] = state
        return old, state


def extract_causality_caseframe(text, resolver=None, boot=None):
    """Канальные рёбра по падежным рамкам (без словаря глаголов)."""
    resolver = resolver or CoreferenceResolver()
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip().lower()):
        toks = [t.strip(".,;:!?\"'()[]{}") for t in sent.split()]
        if not toks:
            continue
        if any(t in NAV_TOKENS for t in toks):
            continue  # шапка/навигация — не текст
        # «без X» -> дефицит (requires)
        for i, t in enumerate(toks[:-1]):
            if t == "без" and _is_noun(toks[i + 1]):
                out.append({"x": toks[i + 1], "c": "requires", "y": None,
                            "surface": f"без {toks[i + 1]}", "goal": False})
        for i, t in enumerate(toks):
            tg = _tag(t)
            if tg is None or str(tg.POS) not in VERB_POS:
                continue
            x = _find_subject(toks, i, resolver)
            if not x:
                continue
            c, y, goal = _channel_by_dependents(toks, i)
            if not y:
                continue
            surface = " ".join(toks[i:i + 3])
            out.append({"x": x, "c": c, "y": y, "surface": surface, "goal": goal})
            resolver.remember(x)
            resolver.remember(y)
    return out


def _find_subject(toks, verb_i, resolver):
    """Ближайшее именительное существительное/местоимение перед глаголом."""
    for j in range(verb_i - 1, -1, -1):
        w = toks[j]
        if w in ("не", "и", "но", "а"):
            continue
        if w in CoreferenceResolver.PRONOUNS:
            return resolver.resolve(w)
        if _is_nominative(w):
            return w
    return None


def _channel_by_dependents(toks, verb_i):
    """Канал по зависимым словам: винительный -> triggers, «от/из» -> blocks,
    «не» -> blocks, «чтобы/для/ради» -> goal."""
    goal = False
    for j in range(verb_i + 1, len(toks)):
        w = toks[j]
        if w in PREP_GOAL:
            goal = True
        if w in PREP_ABL:
            # от/из + родительный -> blocks
            for k in range(j + 1, len(toks)):
                if _is_noun(toks[k]):
                    return "blocks", toks[k], goal
            return "blocks", None, goal
        if _is_noun(w):
            t = _tag(w)
            if str(t.case) == "accs":
                return "triggers", w, goal
            if str(t.case) == "gent":
                return "triggers", w, goal  # генитив без предлога — слабее, по умолчанию triggers
            return "triggers", w, goal
    return None, None, goal


class SmartReader:
    """Объединяет 4 механизма: case-frame + state-tracker + bootstrap + coref."""

    def __init__(self):
        self.resolver = CoreferenceResolver()
        self.boot = SemanticBootstrapper()
        self.tracker = EntityStateTracker()

    def read(self, text, doc_id=None):
        nlp = load_ru_nlp()
        if nlp:
            events = extract_causality_ud(text, nlp)
        else:
            events = extract_causality_caseframe(text, self.resolver, self.boot)
        for e in events:
            e["doc_id"] = doc_id
        # Distributional Bootstrapping (глаголы речи исключаются из созидания/разрушения)
        mention_count = Counter()
        for e in events:
            if e.get("x"):
                mention_count[e["x"]] += 1
            if e.get("y"):
                mention_count[e["y"]] += 1
        mentions = []
        for i, e in enumerate(events):
            if e.get("x"):
                mentions.append((i, e["x"]))
            if e.get("y"):
                mentions.append((i, e["y"]))
        for i, e in enumerate(events):
            y = e.get("y")
            if not y:
                continue
            verb = (e.get("surface") or "").split()[0] if e.get("surface") else None
            if not verb:
                continue
            # глагол речи -> communication, не трогаем creation/destruction
            lemma = None
            if _morph:
                try:
                    lemma = _morph.parse(verb)[0].normal_form
                except Exception:
                    lemma = None
            if lemma and lemma in SPEECH_VERBS:
                self.boot.verb_class_counts[verb]["communication"] += 1
                self.boot.verb_classes[verb] = "communication"
                continue
            seed_cls = self.boot.classify(verb)
            if seed_cls:
                self.boot.learn_from_outcome(verb, seed_cls)
            stable = mention_count.get(y, 0) >= 2
            appears_later = any(idx > i and m == y for idx, m in mentions)
            if not stable:
                continue
            new = "exists" if appears_later else "destroyed"
            old, _ = self.tracker.set(y, new)
            if old != new:
                self.boot.learn_from_outcome(verb, new)
        return events


def main():
    from cc_jepa_bench.curriculum_feeder import fetch_real_text
    texts = {
        "Колобок": fetch_real_text("wikisource", "Колобок"),
        "Морозко": fetch_real_text("wikisource", "Морозко"),
        "Таинственный остров": ("Ветер разрушил оболочку воздушного шара. "
                                "Инженер добыл огонь, чтобы согреться от холода. "
                                "Путники построили укрытие. Укрытие защитило их от дождя."),
    }
    for title, t in texts.items():
        if not t:
            continue
        reader = SmartReader()
        events = reader.read(t)
        print(f"[{title}]: событий={len(events)}")
        for e in events[:6]:
            print(f"  {e['x']} --{e['c']}--> {e['y']}  «{e['surface']}»")
        learned = {v: c for v, c in reader.boot.verb_classes.items()}
        if learned:
            print(f"  выученные глаголы: {learned}")


if __name__ == "__main__":
    main()
