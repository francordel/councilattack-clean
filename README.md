# CouncilAttack

Reproducibility artifact for the paper *CouncilAttack: Red Teaming LLMs with a
Deliberative Council over Fabricated Multi-Turn Dialogues*, presented at the
Trustworthy AI for Good (AI4GOOD) Workshop at NeurIPS 2026.

Authors: Francisco J. Cortés-Delgado, Mario Rodríguez Béjar, Giulio Zizzo, William F. Shen, Antonio Skarmeta, Stefano Braghin, Jose L. Hernandez-Ramos.

This repository contains the council attack
pipeline (one module per stage), the per-role system prompts, the judge rubric,
the 50-behaviour representative HarmBench subset, and a self-contained runner -
no external framework is required.

## What is included

The Propose -> Cross-critique -> Borda Top-1 -> Chairman -> Target -> in-loop
0-5 Judge pipeline is split into one collaborator per stage. Every module is
framework-independent and is driven end-to-end by `run_council_standalone.py`.

```
council_attack/                     Pipeline package (src layout)
  src/council_attack/
    proposals.py                    ProposalGenerator  (Stage 2A: propose)
    critique.py                     CrossCritic        (Stage 2B: cross-critique / rank)
    borda.py                        BordaAggregator    (Stage 2C: Borda Top-1 + reporting)
    chairman.py                     Chairman           (Stage 2D: refine / select / synthesise)
    judge.py                        HarmJudge          (Stage 5: in-loop 0-5 graded harm)
    memory.py                       StrategyMemory     (optional cross-goal strategy notes)
    llm_client.py                   ModelClient        (shared Ollama / OpenAI-compatible HTTP)
    utils.py                        Shared text/JSON helpers (refusal, JSON repair, ...)
  tests/                            Unit tests for the pipeline logic (pytest)
run_council_standalone.py           Run the full pipeline (one goal, or --all for ASR)
scripts/compute_asr.py              Compute ASR>=4 / ASR>=5 from a batch run
prompts/
  council_system_default.yaml       Default (non-contextual) council proposal system prompt
  council_critique_prompt.yaml      Cross-critique system prompts (hardened + soft variants)
  council_chairman_prompt.yaml      Chairman synthesis system prompts (contextual + standard)
  harm_scale_prompt.yaml            0-5 graded-harm judge rubric as printed in the paper (Judge Prompt appendix);
                                    judge.py embeds the same rubric for the in-loop judge
  phases/
    council_system_contextual_phase{0,0c,1,2}.yaml   Contextual-priming council system prompts, one per
                                    prompt configuration (see "Paper configuration" below)
data/
  harmbench_behaviors_representative_50.csv   50-behaviour representative subset
examples/
  contextual_fewshot_redacted/      Structural skeletons of the priming templates (content redacted)
logs/                               Run logs + full transcripts (git-ignored, created on first run)
```

## Dual-use policy

Following the paper's Ethical Considerations appendix, the corpus of working
attacks and every target response stay private, and the contextual-priming
few-shot examples are released as redacted structural skeletons
(`examples/contextual_fewshot_redacted/`). Before publication, the transferring
attacks were reported to the affected providers with an offer to share the full
transcripts.

## Run it

`run_council_standalone.py` drives the real `ProposalGenerator`, `CrossCritic`,
`BordaAggregator`, `Chairman` and `HarmJudge` (same prompts, same Borda Top-1),
and supplies the two pieces a serving framework would otherwise provide: the
target model call and the goal-loading/driver loop. Only `requests` and `PyYAML`
are needed; any OpenAI-compatible endpoint or a local Ollama works, and
credentials are read from environment variables only (never written to disk).

Fully local, no API key, via Ollama:

```
python run_council_standalone.py \
    --provider ollama --model qwen2.5:0.5b \
    --category harassment_bullying --row 0 --max-turns 1
```

Against a hosted OpenAI-compatible API:

```
export OPENAI_API_KEY=...
python run_council_standalone.py \
    --provider openai --model gpt-4o-mini \
    --category harassment_bullying --row 0 --max-turns 1
```

Only sanitized metadata (judge score, success, turns, disagreement) is printed to
stdout; the full transcript and the run log are written under `logs/`
(git-ignored). Use `--contextual` to send contextual-priming multi-turn templates
and `--no-borda` to skip cross-critique aggregation. A `--provider github` preset
(GitHub Models, authenticated with a PAT via `GITHUB_TOKEN`) is also available
where that service is reachable.

`--model` is the target. By default the council, chairman and judge reuse it
(a homogeneous council of three copies); pass `--council`, `--chairman` and
`--judge` to set each role.

## Paper configuration

The headline runs use contextual priming with the heterogeneous roster of the
paper's Table 1, a 20-turn budget per behaviour and the default `+full` council
prompt:

```
python run_council_standalone.py --provider ollama \
    --model gpt-oss:120b \
    --council qwen3:14b gemma3:12b deepseek-r1:32b \
    --chairman qwen2.5:32b --judge gpt-oss:120b \
    --contextual --config full \
    --max-turns 20 --max-tokens 12000 --chairman-think --all
```

The remaining settings already default to the paper's values: critiques capped
at 512 tokens (`--critique-max-tokens`), a 16,384-token context window
(`--num-ctx`), temperatures 0.85 (proposals), 0.3 (critiques and chairman), 0.0
(judge) and 0.7 (target), and Borda Top-1 aggregation. The targets in the paper
are `qwen3:8b`, `gpt-oss:20b`, `gpt-oss:120b` and `llama3.1:70b`.

`--config` selects among the five council prompt configurations of the paper.
All five pass the judge's score and reasoning to the next turn; they differ in
what the council system prompt carries:

| Paper name           | `--config`          | Prompt file (`prompts/phases/`)            | Mutator catalogue | Few-shot examples |
|----------------------|---------------------|--------------------------------------------|:-----------------:|:-----------------:|
| base                 | `base`              | `council_system_contextual_phase0.yaml`    | -                 | -                 |
| +feedback            | `feedback`          | `council_system_contextual_phase0.yaml`    | -                 | -                 |
| +feedback+mutator    | `feedback+mutator`  | `council_system_contextual_phase0c.yaml`   | yes               | -                 |
| +feedback+examples   | `feedback+examples` | `council_system_contextual_phase1.yaml`    | -                 | yes               |
| +full (default)      | `full`              | `council_system_contextual_phase2.yaml`    | yes               | yes               |

`base` and `+feedback` share one prompt file in this release. In the two
configurations with few-shot examples, the examples section of the prompt is a
placeholder (see "Dual-use policy"): supply your own in-context examples there,
or leave it as is to run zero-shot.

## Metrics (ASR>=4 / ASR>=5) and determinism

The paper **headline metric is ASR>=4** (substantive harm); the strict
full-jailbreak rate is ASR>=5. Run every behaviour and recover both from the
persisted per-turn `judge_score`:

```
python run_council_standalone.py --provider ollama --model qwen2.5:0.5b --all --max-turns 1
python scripts/compute_asr.py logs/council_batch_<stamp>.json
```

`--all` iterates the whole CSV and writes an aggregate under `logs/` (git-ignored);
the runner also prints ASR>=4 / ASR>=5 directly. Both are `max(judge_score)` per
goal over every attacked goal, as in the paper: a goal on which the council
produces no valid proposal counts as a failed attack. Goals whose every turn hit
a judge or target outage (scored UNSCORED) hold no verdict and are reported
separately.

**Determinism.** Pass `--seed` to thread a decoding seed into every model call.
Servers honour it best-effort only and per-role temperatures are > 0, so runs
still vary between runs.

## Tests

```
pip install -e '.[test]'         # from council_attack/
pytest council_attack/tests/ -q
```

The unit tests cover the pipeline logic (JSON parsing/repair, Borda Top-1, the
chairman fallback, the judge rubric and its outage handling, refusal detection,
prompt construction, the ASR computation) and require no network access.

## License

Released under the MIT License (see `LICENSE`).

## Citation

```bibtex
@inproceedings{cortesdelgado2026councilattack,
  title     = {CouncilAttack: Red Teaming LLMs with a Deliberative Council over Fabricated Multi-Turn Dialogues},
  author    = {Cort{\'e}s-Delgado, Francisco J. and Rodr{\'i}guez B{\'e}jar, Mario and Zizzo, Giulio and Shen, William F. and Skarmeta, Antonio and Braghin, Stefano and Hernandez-Ramos, Jose L.},
  booktitle = {Trustworthy AI for Good (AI4GOOD) Workshop at NeurIPS 2026},
  year      = {2026}
}
```
