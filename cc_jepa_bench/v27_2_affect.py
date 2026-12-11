"""CC-JEPA v27.2 — ассоциативная модель эмоций и нейромодуляторов (0-LLM).

Нет жёстко зашитых «хороших/плохих» слов: новые узлы нейтральны (valence = 0.0),
кроме базовых гомеостатических якорей (достижение цели / сохранение целостности
= +1.0; разрушение / провал / противоречие = -1.0). Валентность закрепляется за
связкой (контекст + стимул -> исход) по опыту («механизм булочной»): тот же
нейтральный стимул в позитивном контексте получает положительную ассоциацию,
в травмирующем — отрицательную.

Глобальные нейромодуляторы меняют стиль мышления/речи:
  * risk_alert (кортизол/адреналин) — растёт от λ и blocks: осторожность, проверка ограничений.
  * novelty_drive (дофамин) — растёт от закрытия пробелов и подтверждения гипотез.
  * trust_bond (окситоцин) — растёт от успешного опыта: тёплый, эмпатичный тон.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\v27_2_affect.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Гомеостатические якоря исхода (универсальные, не жанровые).
_POSITIVE_OUTCOMES = ("достиг", "сохранил", "успех", "решил", "защитил", "уют",
                      "доверие", "тепл", "спас", "помог")
_NEGATIVE_OUTCOMES = ("разруш", "провал", "противоречие", "потеря", "погиб",
                      "заблокировал", "пожар", "травм", "страх", "избеган", "боль")


def outcome_valence(outcome):
    """Валентность исхода по гомеостатическим якорям (без жанрового хардкода)."""
    o = str(outcome).lower()
    if any(w in o for w in _POSITIVE_OUTCOMES):
        return 1.0
    if any(w in o for w in _NEGATIVE_OUTCOMES):
        return -1.0
    return 0.0


class AssociativeAffectEngine:
    """Ассоциативная память валентностей + нейромодуляторы ядра."""

    def __init__(self):
        self.valence = {}          # (context, stimulus) -> valence [-1..1]
        self.experiences = []      # (context, stimulus, outcome, val)
        self.risk_alert = 0.0
        self.novelty_drive = 0.0
        self.trust_bond = 0.0

    def register_experience(self, context, stimulus, outcome):
        """Контекстное обучение: валентность EMA-обновляется для (контекст, стимул)."""
        v = outcome_valence(outcome)
        key = (context, stimulus)
        self.valence[key] = self.valence.get(key, 0.0) * 0.5 + v * 0.5
        self.experiences.append((context, stimulus, outcome, v))
        if v > 0:
            self.trust_bond = min(1.0, self.trust_bond + 0.2)
            self.novelty_drive = min(1.0, self.novelty_drive + 0.1)
        elif v < 0:
            self.risk_alert = min(1.0, self.risk_alert + 0.2)
        return self.valence[key]

    def valence_of(self, context, stimulus):
        return self.valence.get((context, stimulus), 0.0)

    def sync_from_cortex(self, cortex):
        """Нейромодуляторы из метрик графа (λ, blocks, ToM)."""
        lam = getattr(cortex, "lambda_field", {})
        blocks = sum(1 for _x, c, _y in cortex.causal_edges if c == "blocks")
        self.risk_alert = max(self.risk_alert,
                              min(1.0, (max(lam.values()) if lam else 0.0)
                                  + 0.05 * blocks))
        # закрытие пробелов/расхождений -> дофамин
        mism = len(getattr(cortex, "visual_grounded", {}))
        self.novelty_drive = min(1.0, self.novelty_drive + 0.02 * mism)

    def tone(self):
        """Тон ответа по модуляторам (для verbalize)."""
        if self.trust_bond > self.risk_alert:
            return "warm"      # тёплый, эмпатичный
        if self.risk_alert > 0.5:
            return "cautious"  # осторожный
        return "neutral"


def main():
    print("CC-JEPA v27.2 — ассоциативная модель эмоций (механизм булочной)\n")
    eng = AssociativeAffectEngine()
    # тот же нейтральный стимул «булочная» в двух контекстах
    a = eng.register_experience("уютный визит", "булочная", "уютно")
    b = eng.register_experience("пожар", "булочная", "пожар")
    print(f"  булочная в уютном визите: valence={a:+.1f}")
    print(f"  булочная в пожаре:        valence={b:+.1f}")
    print(f"  нейромодуляторы: risk_alert={eng.risk_alert:.1f}, "
          f"trust_bond={eng.trust_bond:.1f}, novelty={eng.novelty_drive:.1f}")
    print(f"  тон ответа: {eng.tone()}")


if __name__ == "__main__":
    main()
