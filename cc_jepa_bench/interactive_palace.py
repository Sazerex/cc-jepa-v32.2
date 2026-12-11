"""CC-JEPA — интерактивный стенд «Чертоги разума» (CPU, без LLM).

CLI-команды:
  /status      — ступень, изученные произведения, узлы/рёбра/прототипы, вес мозга.
  /train       — потоковое чтение по манифесту (скачать -> прочитать -> экзамен -> удалить).
  /read <path> — разовое изучение пользовательского файла с автоудалением.
  /curiosity   — разрешение вопросов любопытства (ответ пользователя = 1 бит).
  /help, /exit
  <вопрос>     — живой ответ по графу с траекторией волны.

Запуск:  .venv\\Scripts\\python.exe cc_jepa_bench\\interactive_palace.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from cc_jepa_bench.curriculum_feeder import (
    Brain, load_state, save_state, run_curriculum, fetch_text,
    mastery_exam, STREAM_DIR, BRAIN, DATA_DIR,
)
from cc_jepa_bench.v23_3_integration import answer_v23, CORTEX


def _load_cortex():
    import json
    if os.path.exists(CORTEX):
        with open(CORTEX, encoding="utf-8") as f:
            return json.load(f)
    return None


def answer(brain, question):
    """Простой вопрос -> волновой recall по графу (запасной путь v23-ответа)."""
    q = question.strip().lower().rstrip("?")
    # «what does X do?» / «X verb Y?»
    words = q.split()
    for i, w in enumerate(words):
        if w in ("does", "do") and i + 2 < len(words):
            subj = words[i + 1]
            objs = [r for a, r, b in brain.edges if brain.nodes[a] == subj]
            if objs:
                return f"{subj} -> {', '.join(brain.rels[r] for r in objs)}"
    # «X ? Y» — есть ли связь
    for i, w in enumerate(words):
        if i + 2 < len(words):
            a, b = words[i], words[i + 2]
            if brain.reachable(a, b, 3):
                return f"да, {a} — {b} связаны в графе"
    return "не знаю (нет факта в графе)"


def status(brain, state):
    size = os.path.getsize(BRAIN) if os.path.exists(BRAIN) else 0
    audit = state.get("audits", [{}])[-1] if state.get("audits") else {}
    return (f"ступень={state.get('stage','-')} изучено={len(state.get('done',[]))} "
            f"узлов={len(brain.nodes)} рёбер={len(brain.edges)} "
            f"отношений={len(brain.rels)} вес={size} байт\n"
            f"супервизор={audit}")


def main():
    brain = Brain()
    if os.path.exists(BRAIN):
        brain.load(BRAIN)
    state = load_state()
    print("CC-JEPA — интерактивный стенд «Чертоги разума»\n"
          "команды: /status /train /read <path> /curiosity /cortex /help /exit\n"
          "вопросы: «суть главы» | «ошибки героев» | «plan <цель> <ресурсы…>» | факт\n")
    while True:
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not cmd:
            continue
        if cmd == "/exit":
            break
        elif cmd == "/help":
            print("  /status /train /read <path> /curiosity /cortex /help /exit  |  <вопрос>")
            print("  вопросы v23: «суть главы», «ошибки героев», «plan <цель> <рес…>»")
        elif cmd == "/status":
            print(status(brain, state))
        elif cmd == "/cortex":
            import json
            cx = _load_cortex()
            print(json.dumps(cx, ensure_ascii=False, indent=1) if cx else "  (cortex пуст)")
        elif cmd.startswith("/train"):
            results, audit, brain2 = run_curriculum()
            brain = brain2
            print(status(brain, state))
        elif cmd.startswith("/read"):
            path = cmd.split(maxsplit=1)[1] if " " in cmd else None
            if path and os.path.exists(path):
                import spacy
                from cc_jepa_bench.v19_1_self_learning_parser import extract_svo
                nlp = spacy.load("en_core_web_sm")
                text = open(path, encoding="utf-8").read()
                triples, _, _ = extract_svo(nlp, text)
                for s, r, o in triples:
                    brain.add(s, r, o)
                score, _ = mastery_exam(brain, triples)
                print(f"  прочитано: троек {len(triples)}, экзамен {score:.0%}")
                brain.save()
            else:
                print("  укажите существующий путь: /read <path>")
        elif cmd == "/curiosity":
            print("  (разрешение вопросов любопытства: ответьте да/нет)")
            dangling = [brain.nodes[a] for a, r, b in brain.edges
                        if not any(x == a for x, _, _ in brain.edges)]
            print(f"  узлов-тупиков: {len(dangling)} — {dangling[:5]}")
        else:
            print("  " + answer_v23(brain, _load_cortex(), cmd))


if __name__ == "__main__":
    main()
