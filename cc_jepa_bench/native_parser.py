"""CC-JEPA v19.0 — собственный мультиязычный синтаксико-топологический парсер (CPU).

Заменяет внешнюю LLM (Ollama/Qwen) лёгким правиловым парсером (RU/EN/ZH) без
нейросетей: автоопределение языка, лексико-синтаксические шаблоны отношений,
head-noun выделение, локальная анафора. Только CPU, без backprop.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\native_parser.py
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def detect_lang(text):
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0400-\u04ff]", text):
        return "ru"
    return "en"


# лексико-синтаксические шаблоны отношений: (regex, relation)
PATTERNS_EN = [
    (r"(?P<x>.+?)\s+is an?\s+(?P<y>.+)", "is_a"),
    (r"(?P<x>.+?)\s+are\s+(?P<y>.+)", "is_a"),
    (r"(?P<x>.+?)\s+contains?\s+(?P<y>.+)", "contains"),
    (r"(?P<x>.+?)\s+causes?\s+(?P<y>.+)", "causes"),
    (r"(?P<x>.+?)\s+needs?\s+(?P<y>.+)", "needs"),
    (r"(?P<x>.+?)\s+requires?\s+(?P<y>.+)", "needs"),
    (r"(?P<x>.+?)\s+lives?\s+in\s+(?P<y>.+)", "lives_in"),
    (r"(?P<x>.+?)\s+has\s+a\s+(?P<y>.+)", "has_a"),
    (r"(?P<x>.+?)\s+have\s+(?P<y>.+)", "has_a"),
    (r"(?P<x>.+?)\s+releases?\s+(?P<y>.+)", "releases"),
    (r"(?P<x>.+?)\s+absorbs?\s+(?P<y>.+)", "absorbs"),
    (r"(?P<x>.+?)\s+becomes?\s+(?P<y>.+)", "becomes"),
    (r"(?P<x>.+?)\s+is the source of\s+(?P<y>.+)", "source_of"),
    (r"(?P<x>.+?)\s+evaporates?\s+from\s+(?P<y>.+)", "evaporates_from"),
    (r"(?P<x>.+?)\s+condenses?\s+into\s+(?P<y>.+)", "condenses_into"),
    (r"(?P<x>.+?)\s+produces?\s+(?P<y>.+)", "produces"),
    (r"(?P<x>.+?)\s+eats?\s+(?P<y>.+)", "eats"),
    (r"(?P<x>.+?)\s+uses?\s+(?P<y>.+)", "uses"),
]

PATTERNS_RU = [
    (r"(?P<x>.+?)\s+— это\s+(?P<y>.+)", "is_a"),
    (r"(?P<x>.+?)\s+это\s+(?P<y>.+)", "is_a"),
    (r"(?P<x>.+?)\s+содержит\s+(?P<y>.+)", "contains"),
    (r"(?P<x>.+?)\s+вызывает\s+(?P<y>.+)", "causes"),
    (r"(?P<x>.+?)\s+нуждается в\s+(?P<y>.+)", "needs"),
    (r"(?P<x>.+?)\s+живёт в\s+(?P<y>.+)", "lives_in"),
    (r"(?P<x>.+?)\s+выделяет\s+(?P<y>.+)", "releases"),
    (r"(?P<x>.+?)\s+поглощает\s+(?P<y>.+)", "absorbs"),
    (r"(?P<x>.+?)\s+испаряется из\s+(?P<y>.+)", "evaporates_from"),
    (r"(?P<x>.+?)\s+конденсируется в\s+(?P<y>.+)", "condenses_into"),
]

PATTERNS_ZH = [
    (r"(?P<x>.+?)是(?P<y>.+)", "is_a"),
    (r"(?P<x>.+?)包含(?P<y>.+)", "contains"),
    (r"(?P<x>.+?)导致(?P<y>.+)", "causes"),
    (r"(?P<x>.+?)需要(?P<y>.+)", "needs"),
    (r"(?P<x>.+?)生活在(?P<y>.+)", "lives_in"),
    (r"(?P<x>.+?)释放(?P<y>.+)", "releases"),
    (r"(?P<x>.+?)吸收(?P<y>.+)", "absorbs"),
]

STOP_EN = {"the", "a", "an", "of", "in", "from", "during", "and", "to", "with",
           "as", "for", "at", "by", "on", "is", "are", "that", "which", "this",
           "these", "those", "its", "their", "it", "they"}


def head_noun_en(phrase):
    words = [w for w in re.sub(r"[^\w\s\-]", " ", phrase).split()
             if w.lower() not in STOP_EN and not w.replace(".", "").isdigit()]
    if not words:
        return phrase.strip().lower()
    last_of = None
    for i, w in enumerate(words):
        if w.lower() in ("of", "in", "from", "during"):
            last_of = i
    if last_of is not None and last_of + 1 < len(words):
        return words[-1].lower()
    return words[-1].lower()


def head_noun_ru(phrase):
    try:
        import pymorphy3
        morph = pymorphy3.MorphAnalyzer()
        nouns = [w for w in re.sub(r"[^\w\s\-]", " ", phrase).split()
                 if w and any("NOUN" in p.tag for p in morph.parse(w)[:1])]
        if nouns:
            return nouns[-1].lower()
    except Exception:
        pass
    words = re.sub(r"[^\w\s\-]", " ", phrase).split()
    return words[-1].lower() if words else phrase.lower()


def head_noun_zh(phrase):
    try:
        import jieba
        words = [w for w in jieba.lcut(phrase) if w.strip()]
        return words[-1]
    except Exception:
        return phrase.strip()


class NativeStructuralParser:
    def __init__(self):
        self.memory = []  # локальная рабочая память (окно предложений)

    def _head(self, phrase, lang):
        if lang == "en":
            return head_noun_en(phrase)
        if lang == "ru":
            return head_noun_ru(phrase)
        return head_noun_zh(phrase)

    def parse_sentence(self, sentence, lang):
        triples = []
        s = sentence.strip().rstrip(".")
        # анафора: местоимение -> последний субъект из памяти
        s = self._resolve_pronoun(s)
        pats = {"en": PATTERNS_EN, "ru": PATTERNS_RU, "zh": PATTERNS_ZH}[lang]
        for pat, rel in pats:
            m = re.search(pat, s, re.IGNORECASE if lang == "en" else 0)
            if m:
                x = m.group("x").strip().lower()
                y = m.group("y").strip().lower()
                hx = self._head(x, lang)
                hy = self._head(y, lang)
                triples.append((x, hx, rel, y, hy))
                self.memory.append(hx)
                break  # первое совпадение на предложение
        return triples

    def _resolve_pronoun(self, s):
        s_l = s.lower()
        for pron in ("it", "they", "he", "she"):
            if re.match(rf"^{pron}\b", s_l) and self.memory:
                s = self.memory[-1] + s[len(pron):]
                break
        return s

    def parse_text(self, text):
        lang = detect_lang(text)
        sentences = re.split(r"(?<=[.!?。！？])\s*", text.strip())
        triples = []
        for sent in sentences:
            if sent.strip():
                triples.extend(self.parse_sentence(sent, lang))
        return lang, triples


if __name__ == "__main__":
    parser = NativeStructuralParser()
    for text in [
        "The cat is a mammal. The cat eats fish. Fish live in water.",
        "Plants need sunlight. Water evaporates from the ocean.",
        "Вода испаряется из океана. Растения нуждаются в солнце.",
        "植物需要阳光。水从海洋蒸发。",
    ]:
        lang, triples = parser.parse_text(text)
        print(f"[{lang}] {text[:40]}...")
        for x, hx, r, y, hy in triples:
            print(f"    ({x} | {hx}) --{r}--> ({y} | {hy})")
