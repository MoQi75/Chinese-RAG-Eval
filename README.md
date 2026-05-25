# Valid Citations, Weak Grounding

This repository contains the code for:

**Valid Citations, Weak Grounding: Disentangling Evaluation Signals in Chinese RAG**

The project studies whether citation presence and citation identifier validity can be treated as evidence-grounding signals in Chinese retrieval-augmented generation (RAG). The main experiments use ChronoQA with three evidence settings:

- `clean`: original evidence passages are provided.
- `no_evidence`: no evidence passages are provided.
- `controlled_noisy`: legal passage identifiers are preserved while evidence content is replaced with mismatched passages.

The paper argues that Citation Validity is a useful format-level diagnostic, but valid citation identifiers are not sufficient evidence that the cited passages semantically support the generated answer.

## Abstract

Evaluation of retrieval-augmented generation (RAG) often treats citation presence and citation identifier validity as automatic reliability signals. However, valid citation IDs may capture format compliance rather than evidence grounding. This paper presents a diagnostic study of this gap in Chinese RAG by disentangling answer matching, abstention, citation presence, and citation validity. We evaluate Qwen3.5-Flash and DeepSeek-Chat on the full 5,176-example ChronoQA split under clean, no-evidence, and controlled-noisy settings. The controlled-noisy setting preserves the question, prompt format, and legal passage ID space, while replacing the evidence content with mismatched passages. Both models answer and cite frequently under clean evidence and mostly abstain when no evidence is provided. Under controlled-noisy evidence, however, both models still almost always abstain, and when citation markers are produced they are formally valid. Citation Presence reaches 0.5313 for Qwen3.5-Flash and 0.1646 for DeepSeek-Chat, with Citation Validity of 1.0000 for both. An external validation on DRCD further supports this signal separation, particularly for Qwen3.5-Flash. These results suggest that valid citation IDs should be interpreted as format-level diagnostics rather than direct evidence of grounding.

## Repository Layout

```text
configs/              Experiment configuration
data/                 Local raw and processed data directories (ignored)
outputs/              Local generations, evaluations, and tables (ignored)
prompts/              Prompt templates
scripts/              Data preparation, generation, evaluation, and analysis scripts
src/                  Shared Python utilities
requirements.txt      Python dependencies
```

Large datasets, model generations, evaluation outputs, derived result tables, and local paper source files are intentionally excluded from version control. The repository is intended for code release and reproducibility scaffolding without API keys or generated experiment artifacts.

## Setup

```bash
python -m venv .venv
pip install -r requirements.txt
```

Model API keys should be provided through environment variables such as `OPENAI_API_KEY`; do not commit keys or `.env` files.

## Typical Workflow

Build or inspect processed inputs:

```bash
python scripts/build_chronoqa_full.py
python scripts/build_drcd_dev.py
```

Run generation with sharded outputs when calling external APIs:

```bash
python scripts/run_sharded_generation.py --help
```

Run automatic evaluation and citation diagnostics:

```bash
python scripts/run_evaluation.py --help
python scripts/analyze_citations.py --help
python scripts/analyze_abstention_citation_coupling.py --help
```

The scripts write to `outputs/`, which is ignored by Git.

## Main Conclusion

This study examined the gap between valid citations and weak evidence grounding in Chinese retrieval-augmented generation. Using the full 5,176-example ChronoQA split, we evaluated Qwen3.5-Flash and DeepSeek-Chat under clean, no-evidence, and controlled-noisy settings, with DRCD serving as an external validation set. The main finding is that citation-format behavior can separate sharply from answer matching and abstention behavior: under controlled-noisy evidence, the models almost always abstain and answer matching is low, but they can still produce formally valid citations because legal passage identifiers remain available in the prompt.

Citation Validity remains useful as a format-level diagnostic, but valid citation identifiers do not by themselves establish evidence grounding. Chinese RAG evaluation should separately report answer-side metrics, abstention, Citation Presence, Citation Validity, and, where possible, semantic support judgments.

## Version-Control Policy

The `.gitignore` excludes:

- API keys and local environment files
- raw and processed datasets
- model generations, evaluations, and result outputs
- local paper source and LaTeX build artifacts
- exploratory notebooks, draft notes, and local figure sources

Before publishing, run:

```bash
git status --ignored
git ls-files --others --exclude-standard
```

to verify that only code and paper source files are staged.
