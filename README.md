# Valid Citations, Weak Grounding

This repository contains the code and paper source for:

**Valid Citations, Weak Grounding: Disentangling Evaluation Signals in Chinese RAG**

The project studies whether citation presence and citation identifier validity can be treated as evidence-grounding signals in Chinese retrieval-augmented generation (RAG). The main experiments use ChronoQA with three evidence settings:

- `clean`: original evidence passages are provided.
- `no_evidence`: no evidence passages are provided.
- `controlled_noisy`: legal passage identifiers are preserved while evidence content is replaced with mismatched passages.

The paper argues that Citation Validity is a useful format-level diagnostic, but valid citation identifiers are not sufficient evidence that the cited passages semantically support the generated answer.

## Repository Layout

```text
configs/              Experiment configuration
data/                 Local raw and processed data directories (ignored)
outputs/              Local generations, evaluations, and tables (ignored)
paper/                LNCS paper source, references, tables, and figures
prompts/              Prompt templates
scripts/              Data preparation, generation, evaluation, and analysis scripts
src/                  Shared Python utilities
requirements.txt      Python dependencies
```

Large datasets, model generations, evaluation outputs, and derived result tables are intentionally excluded from version control. The committed `paper/tables/*.tex` and `paper/figures/*.jpg` files are the lightweight paper artifacts needed to build the manuscript.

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

## Paper

The LNCS paper source is in `paper/`.

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The repository includes `llncs.cls`, `splncs04.bst`, paper figures, table `.tex` files, and `references.bib` so the manuscript can be rebuilt from source.

## Version-Control Policy

The `.gitignore` excludes:

- API keys and local environment files
- raw and processed datasets
- model generations, evaluations, and result outputs
- LaTeX build artifacts
- exploratory notebooks, draft notes, and local figure sources

Before publishing, run:

```bash
git status --ignored
git ls-files --others --exclude-standard
```

to verify that only code and paper source files are staged.
