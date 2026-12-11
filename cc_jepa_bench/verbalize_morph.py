"""CC-JEPA v32.0 — морфологическое согласование (число/падеж) для verbalize.

Закрывает шероховатости:
  * «медиаторы приводит» -> «медиаторы приводят» (число субъекта);
  * «уход от зайцу» -> «уход от зайца» (падеж после предлога);
  * «между лестью и гибелью» -> согласование творительного по головному слову.

0-LLM, Pure CPU, pymorphy3 с безопасным fallback.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    import pymorphy3
    _morph = pymorphy3.MorphAnalyzer()
except Exception:  # noqa: BLE001
    _morph = None

# предлог -> падеж
_PREP_CASE = {"от": "gent", "из": "gent", "из-за": "gent", "для": "gent",
              "к": "datv", "по": "datv", "между": "ablt", "с": "ablt",
              "при": "loct", "в": "loct", "на": "loct", "о": "loct"}


def _number(word):
    if not _morph:
        return None
    try:
        return str(_morph.parse(word)[0].tag.number)
    except Exception:
        return None


def agree_verb(verb, subject):
    """Согласовать глагол с числом субъекта: «медиаторы приводят», «инсулин приводит»."""
    if not _morph or not subject:
        return verb
    num = _number(subject)
    if num == "plur" and verb.endswith("ит"):
        return verb[:-2] + "ят"   # приводит -> приводят, снижает -> снижают
    if num == "plur" and verb.endswith("ёт"):
        return verb[:-2] + "ут"   # ведёт -> ведут
    return verb


def agree_prep(prep, noun):
    """Падеж существительного после предлога: «от зайца», «к стене», «между лестью»."""
    case = _PREP_CASE.get(prep)
    if not case or not _morph:
        return noun
    try:
        parts = str(noun).split()
        p = _morph.parse(parts[0])[0]
        inf = p.inflect({case})
        head = inf.word if inf else parts[0]
        return " ".join([head] + parts[1:])
    except Exception:
        return noun


def agree_between(noun):
    """Творительный падеж (для «между X и Y»): «гибель колобка» -> «гибелью колобка»."""
    return agree_prep("между", noun)


def polish_edge(verb, subject, obj, prep=None):
    """Согласовать глагол по субъекту и объект по предлогу."""
    v = agree_verb(verb, subject)
    o = agree_prep(prep, obj) if prep else obj
    return v, o


def main():
    print("CC-JEPA v32.0 — морфологическое согласование\n")
    print("  медиаторы + приводит ->", agree_verb("приводит", "медиаторы"))
    print("  инсулин  + приводит ->", agree_verb("приводит", "инсулин"))
    print("  от зайцу ->", agree_prep("от", "зайцу"))
    print("  между гибель колобка ->", agree_between("гибель колобка"))


if __name__ == "__main__":
    main()
