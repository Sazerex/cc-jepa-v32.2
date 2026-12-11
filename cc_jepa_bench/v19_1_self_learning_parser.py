"""CC-JEPA v19.1 — самообучающийся синтаксический экстрактор (dependency paths, CPU).

Замена линейных шаблонов v19.0 деревом зависимостей (spaCy, без LLM): извлекает
тройки через синтаксические пути (nsubj → ROOT → dobj / prep → pobj / attr),
схлопывает их в L1-прототипы путей по частоте (самообучение грамматики), с
иммунным фильтром (опора на текст + порог частоты + абстракция от лексики).

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v19_1_self_learning_parser.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.v12_skill_ensemble import KnowledgeGraph
from cc_jepa_bench.v15_bge_m3 import load_bge_m3, embed_cls
from cc_jepa_bench.v15_1 import RelationClusters
from cc_jepa_bench.v15_2 import TopoEntityResolver
from cc_jepa_bench.v15_3 import reachable_undirected
from cc_jepa_bench.v19_full_palace_pipeline import fetch_article

ARTICLES = ["Water cycle", "Carbon cycle", "Nitrogen cycle", "Photosynthesis",
            "Evaporation", "Condensation", "Plate tectonics", "Ocean current"]

FACTS = [
    ("ocean", "evaporation"), ("water", "vapor"), ("evaporation", "heat"),
    ("condensation", "energy"), ("plant", "sunlight"), ("water", "evaporation"),
]


STOP = {"i", "it", "he", "she", "they", "we", "you", "me", "him", "her", "them",
        "us", "who", "whom", "which", "that", "this", "these", "those", "a", "an",
        "the", "each", "every", "my", "his", "its", "our", "their", "your", "one",
        "ones", "some", "any", "no", "all", "both", "what", "when", "where", "why",
        "how", "and", "or", "but", "if", "so", "then", "there", "here", "more",
        "much", "many", "other", "such", "own", "same",
        # русские стоп-слова (для Викитеки)
        "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
        "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
        "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
        "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
        "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "опять",
        "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может",
        "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их",
        "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
        "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
        "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти",
        "мой", "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех",
        "никогда", "можно", "при", "наконец", "два", "об", "другой", "хоть",
        "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего",
        "них", "какая", "много", "разве", "три", "эту", "моя", "впрочем",
        "хорошо", "свою", "этой", "перед", "иногда", "лучше", "чуть", "том",
        "нельзя", "такой", "им", "более", "всегда", "конечно", "всю", "между",
        # китайские стоп-слова (для ZH)
        "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都", "一",
        "他", "这", "那", "也", "之", "与", "及", "或", "而", "但", "又", "很",
        "到", "说", "去", "会", "着", "被", "把", "还", "要", "于", "对", "为",
        "以", "个", "们", "中", "上", "下", "其", "等", "所", "从", "向", "并"}


def clean_entity(text):
    """Нижний регистр + отсечка местоимений/стоп-слов/цифр/коротышей."""
    w = text.lower().strip().strip(".,;:!?\"'()[]")
    if not w or w in STOP or len(w) < 2 or any(c.isdigit() for c in w):
        return None
    return w


def _head(phrase):
    """Ядерное слово фразы: последнее не-стоп-слово, без краевой пунктуации.

    Очищает «dear!», «earlier,», «romulus.» -> «dear», «earlier», «romulus»,
    отсекая функциональные хвосты (санитария узлов перед Centrality/ToM/L3).
    """
    _punct = ".,;:!?\"'()[]{}«»„“”…—–-"
    words = []
    for w in phrase.lower().split():
        w = w.strip(_punct)
        if w and w not in STOP and len(w) > 1 and not any(c.isdigit() for c in w):
            words.append(w)
    return words[-1] if words else None


def readable_phrase(s, max_words=6):
    """Нормализованная читаемая фраза действия/состояния (для вербализации).

    «ожидала приданого и замужества» -> «ожидала_приданого_и_замужества»;
    «считала, что муки нет» -> «считала_что_муки_нет». Пусто -> None.
    """
    import re
    s = re.sub(r"[^\w\s\u0400-\u04FF-]", " ", (s or "").lower())
    toks = [t for t in s.split() if len(t) > 1 and not any(c.isdigit() for c in t)]
    return "_".join(toks[:max_words]) if toks else None


def stem_word(w):
    """Грубый стем (EN + RU): нижний регистр, срез словоизменительных суффиксов."""
    w = (w or "").lower().strip(".,;:!?\"'()[]{}«»„“”—–-")
    if not w:
        return w
    if any("а" <= c <= "я" or c == "ё" for c in w):
        for suf in ("иями", "ами", "ями", "иях", "ях", "ах", "иями", "ями",
                    "ов", "ев", "ёв", "ей", "ом", "ем", "ой", "ою", "ею",
                    "ую", "юю", "ого", "его", "ому", "ему", "ыми", "ими",
                    "ым", "им", "ая", "яя", "ое", "ее", "ые", "ие", "ий",
                    "ый", "а", "я", "о", "е", "ы", "и", "у", "ю"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[:-len(suf)]
        return w
    for suf in ("ing", "ies", "ied", "ed", "es", "s", "ly", "er", "est"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)]
    return w


def stem_match(a, b, nlp=None):
    """Мягкое выравнивание словоформ: falling↔fell, лиса↔лисица, settlers↔settler,
    survive↔survival (стем/лемма/префиксное перекрытие)."""
    a, b = (a or "").lower().strip(".,;:!?\"'()[]{}«»„“”—–-"), \
           (b or "").lower().strip(".,;:!?\"'()[]{}«»„“”—–-")
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = stem_word(a), stem_word(b)
    if sa and sb and sa == sb:
        return True
    if nlp is not None:
        try:
            la = nlp(a)[0].lemma_
            lb = nlp(b)[0].lemma_
            if la and lb and (la == lb or la == sa or lb == sb
                              or stem_word(la) == stem_word(lb)):
                return True
        except Exception:
            pass
    cyr = any("а" <= c <= "я" or c == "ё" for c in sa + sb)
    mn = 3 if cyr else 4
    if len(sa) >= mn and len(sb) >= mn and (sa.startswith(sb) or sb.startswith(sa)):
        return True
    i = 0
    while i < len(sa) and i < len(sb) and sa[i] == sb[i]:
        i += 1
    return i >= mn


REQUIRES_PATTERNS = [
    (r"to\s+(.+?)\s+(?:you|one|we)\s+(?:need|require|must have)\s+(.+?)[.,;]", 1, 2),
    (r"(.+?)\s+requires?\s+(.+?)[.,;]", 1, 2),
    (r"(.+?)\s+needs?\s+(.+?)[.,;]", 1, 2),
    (r"(.+?)\s+depends?\s+on\s+(.+?)[.,;]", 1, 2),
    (r"without\s+(.+?),\s+(.+?)\s+(?:cannot|can't|cant)", 2, 1),
    (r"(.+?)\s+(?:is|was|are|were)\s+necessary\s+for\s+(.+?)[.,;]", 2, 1),
    (r"(.+?)\s+(?:is|was|are|were)\s+needed\s+for\s+(.+?)[.,;]", 2, 1),
    (r"(.+?)\s+is\s+needed\s+to\s+(.+?)[.,;]", 2, 1),
]

# слабые/абстрактные «хвосты» — не материалы и не причины (now, attention, time...)
WEAK_REQUIRES = {"now", "today", "to-day", "tomorrow", "yesterday", "attention",
                 "care", "effort", "time", "patience", "skill", "way", "help",
                 "assistance", "thing", "things", "respect", "order", "purpose",
                 "courage", "strength", "knowledge", "understanding", "faith",
                 "hope", "reason", "necessity", "occasion", "happiness", "state",
                 "felicity", "pleasure", "fortune", "industry", "consent",
                 "diligence", "enterprise", "extremes", "shrewdness", "wisdom",
                 "intelligence", "skill", "ability"}


# Три каузальных канала: resource-зависимость / событийная каузальность / ограничение.
# Универсальные лексико-синтаксические шаблоны — без тематического словаря.
CAUSAL_PATTERNS = {
    "requires": [
        (r"to\s+(.+?)\s+(?:you|one|we)\s+(?:need|require|must have)\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+requires?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+needs?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+depends?\s+on\s+(.+?)[.,;]", 1, 2),
        (r"without\s+(.+?),\s+(.+?)\s+(?:cannot|can't|cant)", 2, 1),
        (r"(.+?)\s+(?:is|was|are|were)\s+necessary\s+for\s+(.+?)[.,;]", 2, 1),
        (r"(.+?)\s+(?:is|was|are|were)\s+needed\s+for\s+(.+?)[.,;]", 2, 1),
    ],
    "triggers": [
        (r"(.+?)\s+causes?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+leads?\s+to\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+results?\s+in\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+triggers?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+makes?\s+(.+?)\s+(?:happen|occur|fall|rise)", 1, 2),
        (r"(.+?)\s+brings?\s+about\s+(.+?)[.,;]", 1, 2),
    ],
    "blocks": [
        (r"(.+?)\s+prevents?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+blocks?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+stops?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+hinders?\s+(.+?)[.,;]", 1, 2),
        (r"(.+?)\s+prevents?\s+(.+?)\s+from\s+", 1, 2),
    ],
}


def extract_causality(text):
    """Три каузальных канала (requires/triggers/blocks) из текста, без LLM.

    Фильтрация — универсальная структурная (head-noun + отсев абстрактных
    «хвостов» WEAK_REQUIRES), без тематического словаря материалов.
    """
    import re
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        s = sent.lower().strip()
        for channel, pats in CAUSAL_PATTERNS.items():
            for pat, xi, yi in pats:
                m = re.search(pat, s)
                if m:
                    x = _head(m.group(xi))
                    y = _head(m.group(yi))
                    if (x and y and x != y
                            and x not in WEAK_REQUIRES and y not in WEAK_REQUIRES):
                        out.append((x, channel, y))
                    break
    return out


def extract_requires(text):
    """Обратно-совместимая обёртка: только канал requires."""
    return [(x, "requires", y) for x, c, y in extract_causality(text) if c == "requires"]


def prune_dead_ends(triples):
    """Dead-End Pruning: убрать `X --requires--> Y`, если Y — абстрактный тупик.

    Y отбрасывается, если он в WEAK_REQUIRES или его суммарная каузальная степень
    <= 1 (появляется только как объект requires и нигде больше — ни в triggers,
    ни в blocks). Базовые ресурсы (clay/wood/iron_ore) сохраняются, т.к. участвуют
    в событиях (степень > 1).
    """
    from collections import Counter
    deg = Counter()
    for x, c, y in triples:
        deg[x] += 1
        deg[y] += 1
    out = []
    for x, c, y in triples:
        if c == "requires" and (y in WEAK_REQUIRES or deg[y] <= 1):
            continue
        out.append((x, c, y))
    return out


def _add(triples, patterns, pat, s, r, o):
    cs, co = clean_entity(s), clean_entity(o)
    if cs and co:
        patterns[pat] += 1
        triples.append((cs, r, co))


def extract_svo(nlp, text, min_freq=3):
    """Извлечь тройки через синтаксические пути + собрать L1-прототипы путей.

    Субъект/объект нормализуются (нижний регистр) и фильтруются от местоимений
    и стоп-слов — «чистое обучение» без мусора.
    """
    triples = []
    patterns = Counter()
    for sent in nlp(text).sents:
        for tok in sent:
            if tok.pos_ != "VERB":
                continue
            subj = next((c for c in tok.children
                         if c.dep_ in ("nsubj", "nsubjpass")), None)
            if subj is None:
                continue
            # прямой объект / предложный
            for c in tok.children:
                if c.dep_ == "dobj":
                    _add(triples, patterns, ("nsubj", "VERB", "dobj"),
                         subj.text, tok.lemma_, c.text)
                elif c.dep_ == "prep":
                    pobj = next((g for g in c.children if g.dep_ == "pobj"), None)
                    if pobj:
                        _add(triples, patterns, ("nsubj", "VERB", "prep", "pobj"),
                             subj.text, f"{tok.lemma_}_{c.text.lower()}", pobj.text)
            # пассив: "Y is absorbed by X" -> X absorbs Y
            for c in tok.children:
                if c.dep_ == "agent":
                    by = next((g for g in c.children if g.dep_ == "pobj"), None)
                    if by:
                        _add(triples, patterns, ("nsubjpass", "VERB", "agent"),
                             by.text, tok.lemma_, subj.text)
            # копула: "X is a Y" / "X is the source of Y"
            for c in tok.children:
                if c.dep_ == "attr":
                    _add(triples, patterns, ("nsubj", "VERB", "attr"),
                         subj.text, "is_a", c.text)
                    for d in c.children:
                        if d.dep_ == "prep":
                            pobj = next((g for g in d.children if g.dep_ == "pobj"), None)
                            if pobj:
                                _add(triples, patterns, ("attr", "prep", "pobj"),
                                     c.text, f"of_{d.text.lower()}", pobj.text)
    protos = {p for p, f in patterns.items() if f >= min_freq}
    return triples, patterns, protos


class SelfLearningCausalParser:
    """Самообучающийся 3-канальный парсер (v21.1 «Детский сад → Школа → Институт»).

    На этапе «Детского сада» учителя (nuextract/phi4-mini) дают эталонные тройки;
    парсер выравнивает их по исходному тексту и запоминает (глагол-мост, канал)
    с частотой. Иммунный фильтр: паттерн допускается при частоте >= min_freq и
    мосте не из STOP/WEAK_REQUIRES/BRIDGE_STOP. Согласованность consistency =
    доля троек учителя, чей паттерн прошёл фильтр; по достижении порога учитель
    отключается, и книгу дочитывает только CPU-парсер.
    """

    # служебные предлоги/вспомогательные глаголы — не могут быть мостом-каузатором
    BRIDGE_STOP = {
        "from", "of", "with", "by", "on", "at", "to", "in", "for", "into",
        "upon", "about", "over", "under", "through", "between", "against",
        "during", "without", "within", "along", "across", "toward", "towards",
        "than", "as", "like", "out", "up", "down", "off", "be", "been", "being",
        "is", "was", "were", "are", "am", "had", "has", "have", "did", "do",
        "does", "will", "would", "shall", "should", "may", "might", "can",
        "could", "must", "not", "no", "very", "also", "just", "only", "even",
        "then", "there", "here", "thus", "hence", "therefore", "however",
        "still", "yet", "now", "once", "again", "ever", "never", "still",
    }

    def __init__(self, min_freq=2):
        self.patterns = Counter()        # (bridge, channel) -> freq
        self.min_freq = min_freq
        self.teacher_triples = []        # кэш эталонов для согласованности
        self.teacher_keys = []           # (bridge, channel) для каждой тройки
        self.llm_enabled = True
        self.nlp = None                  # опциональный лемматизатор (spaCy)
        self.matched = 0                 # сколько эталонов выровнено по тексту

    def _toks(self, s):
        return [t.strip(".,;:!?\"'()[]{}«»„“”—–-") for t in s.split()]

    def _find(self, toks, head):
        for i, t in enumerate(toks):
            if stem_match(t, head, self.nlp):
                return i
        return -1

    def _bridge_word(self, mid):
        return next((w for w in reversed(mid)
                     if w not in STOP and w not in WEAK_REQUIRES
                     and w not in self.BRIDGE_STOP and len(w) > 1), None)

    def learn(self, text, teacher_triples, nlp=None):
        """Выучить паттерны из эталонных троек, выровненных по тексту (fuzzy).

        Выравнивание по всему чанку (не только внутри одного предложения): x и y
        ищутся мягко (стем/лемма/префикс); мост-глагол берётся, если оба в одном
        предложении. matched считает тройки, у которых оба head найдены в тексте.
        """
        if nlp is not None:
            self.nlp = nlp
        all_toks = self._toks(text.lower())
        sents = [self._toks(s.lower()) for s in re.split(r"(?<=[.!?])\s+", text.strip())]
        for x, c, y in teacher_triples:
            self.teacher_triples.append((x, c, y))
            key = None
            xi = self._find(all_toks, x)
            yi = self._find(all_toks, y)
            if xi >= 0 and yi >= 0:
                self.matched += 1
                for toks in sents:
                    bi = self._find(toks, x)
                    bj = self._find(toks, y)
                    if bi >= 0 and bj >= 0:
                        mid = toks[min(bi, bj) + 1:max(bi, bj)]
                        bridge = self._bridge_word(mid)
                        if bridge:
                            key = (bridge, c)
                            self.patterns[key] += 1
                        break
            self.teacher_keys.append(key)

    def accepted(self):
        return {p for p, f in self.patterns.items() if f >= self.min_freq}

    def consistency(self):
        """Согласованность с учителем: доля эталонов, выровненных по тексту."""
        if not self.teacher_triples:
            return 0.0
        return self.matched / len(self.teacher_triples)

    def extract(self, text, nlp=None):
        """Извлечь 3 канала: выученные паттерны + regex-фолбэк."""
        if nlp is not None:
            self.nlp = nlp
        out = set()
        sents = re.split(r"(?<=[.!?])\s+", text.strip().lower())
        for (bridge, c) in self.accepted():
            for s in sents:
                toks = self._toks(s)
                if bridge in toks:
                    bi = toks.index(bridge)
                    x = _head(" ".join(toks[:bi]))
                    y = _head(" ".join(toks[bi + 1:]))
                    if x and y and x != y and x not in WEAK_REQUIRES and y not in WEAK_REQUIRES:
                        out.add((x, c, y))
        for t in extract_causality(text):
            out.add(t)
        return sorted(out)


def main():
    print("CC-JEPA v19.1 — dependency-path экстрактор (CPU)\n")
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm")
    except Exception:
        import spacy.cli
        spacy.cli.download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")

    t0 = time.perf_counter()
    all_triples = []
    all_patterns = Counter()
    all_protos = set()
    for t in ARTICLES:
        text = fetch_article(t)
        triples, pats, protos = extract_svo(nlp, text)
        all_triples.extend(triples)
        all_patterns.update(pats)
        all_protos |= protos
    t_read = time.perf_counter() - t0

    print(f"  dependency-path: {len(all_triples)} троек за {t_read:.2f} с (CPU, "
          f"0 ГБ LLM) — v19.0 было 38, Qwen-27B 353")
    print(f"  L1-прототипов путей (частых >=3): {len(all_protos)} "
          f"{sorted(all_protos)[:8]}")

    tok_s, model_s = load_bge_m3()

    def enc(texts):
        return embed_cls(tok_s, model_s, texts)

    rel_cluster = RelationClusters(enc)
    for s, r, o in all_triples:
        rel_cluster.cluster(r)
    raw_g = KnowledgeGraph()
    for s, r, o in all_triples:
        raw_g.add(s.lower(), r, o.lower())
    resolver = TopoEntityResolver(enc, raw_g)
    g = KnowledgeGraph()
    for s, r, o in all_triples:
        cs = resolver.resolve(s.lower())
        co = resolver.resolve(o.lower())
        g.add(cs, r, co)

    nodes = set(g.out) | {o for s in g.out for r in g.out[s] for o in g.out[s][r]}
    print(f"  граф: {len(nodes)} узлов, {g.n_edges} рёбер, "
          f"{len(rel_cluster.prototypes)} L1-отношений")

    ok = 0
    print("\n  факт-чек:")
    for s, o in FACTS:
        h = reachable_undirected(g, s, o, max_depth=3)
        ok += h
        print(f"    ({s} -> {o}): {'есть' if h else 'нет'}")
    print(f"\n  факты: {ok}/{len(FACTS)} (v19.0 было 0/6, Qwen-27B 5/6)")


if __name__ == "__main__":
    main()
