[![DOI](https://zenodo.org/badge/github/1492623034.svg)](https://doi.org/10.5281/zenodo.25091299)
# CC-JEPA v32.2

**A deterministic, hallucination-free 12-channel cognitive graph architecture.**
**0 generative LLM · Pure CPU · No backprop.**

CC-JEPA builds and *thinks over* a causal knowledge graph extracted from text,
vision and audio, and answers by walking the graph — not by sampling a language
model. Every answer is traceable to an explicit edge, and hypotheses are labelled
as hypotheses ("assumption") rather than stated as facts.

> **Bottom line:** the extractor is deterministic (`Fabrication-Rate = 0.000`);
> the architecture separates *facts* from *hypotheses* explicitly; and it scales
> to 1,000,000+ nodes with a linear-time centrality on pure CPU.

---

## What it is

A stack of small, testable modules that together form a cognitive loop:

```
 text (RU/EN)  ──►  UD + case-frame extractor  ──►  12-channel causal graph + hyper-edges
 video ──► DINOv2 key-frames ──► spatial_rel / temporal_rel edges
 audio ──► faster-whisper ──► communicates / temporal_rel edges
                                                   │
                    ┌──────────────────────────────┤
                    ▼                              ▼
        ThinkingLoop (4 steps)            CognitiveCortex (graph state)
        1. spreading activation          · centrality (fast, O(k·(N+E)))
        2. AbductiveReasoner             · λ-wave risk (backpropagation)
        3. CounterfactualSandbox         · L3 motif factorization
        4. self-critique (confidence)    · Theory-of-Mind belief graphs
                    │                              · constructed (somatic) affect
                    ▼
        deterministic verbalizer (pymorphy3 morphology)
        "Known: A, B. Presumably, the cause is «C» (confidence 40%)."
```

### Channels (≈ 12)

| group | channels |
|---|---|
| dynamic causal | `requires` · `triggers` · `blocks` |
| structural (ontology) | `is_a` · `part_of` · `located_at` · `used_for` · `motivated_by` |
| social / modal | `communication` · `spatial_rel` · `temporal_rel` · `resembles` (analogy) |

Edges carry **qualitative trend** qualifiers (`+1` strengthens, `−1` weakens) and
participate in **N-ary hyper-edges** with conditions.

---

## Honest numbers

### Golden benchmark — 8 domains, 40 examples (`tests/golden/golden.json`)

| metric | value |
|---|---|
| Extractor-Precision | 0.667 |
| Extractor-Recall | 0.646 |
| **Extractor-F1** | **0.656** |
| Channel-Acc | 0.738 |
| Trend-Acc | 0.786 |
| Extractor-Noise-Rate | 0.333 |
| **Fabrication-Rate** | **0.000** |

`Fabrication-Rate` measures *invented* edges (the extractor invents none: it is
deterministic). `Noise-Rate` is the more honest proxy for extraction *error*
(false positives), reported separately.

### Scaling benchmark — 1,000,000 nodes (`tests/test_v32_2_scale.py`)

| metric | value | target |
|---|---|---|
| centrality (k=10 iterations) | ~4.1 s | linear O(k·(N+E)), no combinatorial blow-up |
| peak RAM | 434 MB | < 500 MB |
| λ-wave (local subgraph) | 0.2 ms | < 20 ms |
| ThinkingLoop (local) | 0.1 ms | < 20 ms |
| Extractor-F1 after scaling | 0.656 | degradation = 0 |

The old exact centrality was O(N³); `v32_2_centrality.py` replaces it with a
damped causal wave (in-reach × out-reach) that reproduces the exact ranking
(Spearman 1.00 / 0.99 on small graphs).

---

## Quick Start (2 minutes)

```bash
# 1) all 231+ offline tests
python run_all.py

# 2) golden-benchmark evaluation
python cc_jepa_bench/v32_0_eval.py

# 3) live interactive demo (graph + ThinkingLoop + dialogue)
python demo.py
```

Requires Python 3.10+. Install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download ru_core_news_sm   # Russian UD model for the parser
```

`run_all.py --offline` skips network / Ollama-dependent tests (LLM-teacher).
To run those, start Ollama (`localhost:11434`) with the models listed in the
module `cc_jepa_bench/ollama_teacher.py`.

---

## Repository layout

```
cc_jepa_bench/          # the cognitive stack (v23.2 … v32.2 + parser/verbalizer)
  v23_6_smart_extractor.py   # UD + case-frame extractor (0-LLM)
  v23_3_integration.py       # CognitiveCortex: 12-channel graph + hyper-edges
  v23_2_wave.py              # λ-wave backpropagation + wave advisor
  v27_3_sandbox.py           # CounterfactualSandbox + L3 MotifMiner
  v32_1_abduction.py         # AbductiveReasoner (rule/ontology/analogy)
  v32_1_thinking_loop.py     # 4-step ThinkingLoop
  v32_2_centrality.py        # fast O(k·(N+E)) centrality + scale benchmark
  v32_0_eval.py              # golden-benchmark metrics
  verbalize.py / verbalize_morph.py  # deterministic Russian verbalizer
tests/                  # 231+ acceptance tests
  golden/golden.json    # the golden benchmark (8 domains, 40 examples)
run_all.py              # single-runner for every test + results/OVERVIEW.md
demo.py                 # interactive demo
THEORY.md               # theoretical backbone (D₄-invariance, no forgetting, …)
requirements.txt        # minimal CPU dependencies
LICENSE                 # GNU AGPLv3 (see dual-licensing note)
CITATION.cff            # citation metadata (GitHub → Zenodo DOI)
```

---

## Design principles

1. **Deterministic, no fabrication** — extraction and verbalization are rule-based;
   generative LLMs are used only as an *optional* teacher, never at inference.
2. **Facts ≠ hypotheses** — abduction produces `modality="hypothesis"` edges with a
   confidence score; the verbalizer says "presumably" instead of asserting.
3. **Local, CPU-friendly learning** — no global backprop; updates are local rules
   inside `torch.no_grad()` where an encoder is used (frozen DINOv2, CPU).
4. **Everything is testable** — one command reproduces every claim in this README.

---

## Citation

If you use CC-JEPA in research, cite it via `CITATION.cff` (GitHub and Zenodo
read it automatically and issue a DOI):

> Popov, D. (2026). *CC-JEPA: A Deterministic 12-Channel Cognitive Graph
> Architecture (0-LLM, Pure CPU)*. v32.2.0.

## License

GNU **AGPLv3** — free for research and open source. AGPLv3 requires that a
modified version served over a network must offer its source. A separate
**commercial license** (without copyleft obligations) is available on request —
see the note at the top of `LICENSE`.
