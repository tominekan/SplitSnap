# SplitSnap (CIS 5810 final project)

Photograph a restaurant receipt, extract the line items, subtotal, tax, tip and total, then split the bill.
This repo holds a **classic pipeline** (rectification, preprocessing, Tesseract or EasyOCR, a rule-based
layout parser and an arithmetic checksum), measured one iteration at a time, and a **VLM reference**
(Gemini 3.5 Flash) scored the same way.

- `TODOS.md`: plan, progress and deadlines
- `DECISIONS.md`: every design decision, its tradeoffs and the evidence for it (D01–D24)
- `results/summary.md`: the full ablation table; `results/vlm_summary_gemini-3.5-flash.md`: VLM vs classic
- `notebooks/results.ipynb`: plots of every metric (also saved in `figures/results/`)
- `docs/reports/`: course reports

## Where we are (test splits)

| | CORD item F1 | CORD total acc | SRD item F1 | SRD total acc | SRD CER ↓ |
|---|---|---|---|---|---|
| B0: Tesseract on the raw photo, regex parser | 0.213 | 0.126 | 0.483 | 0.232 | 0.393 |
| Tesseract + rectify + preprocess + layout parser | 0.464 | 0.305 | **0.613** | 0.554 | **0.245** |
| EasyOCR + rectify + layout parser v2 + payment filter | **0.523** | **0.474** | 0.441 | **0.571** | 0.250 |
| Tesseract pipeline with hand-labeled corners (upper bound) | 0.472 | 0.295 | 0.702 | 0.548 | 0.178 |
| VLM reference: Gemini 3.5 Flash | 0.934 | 0.989 | 0.913 | 0.964 | 0.105 |

CORD: 100 Indonesian receipts. SRD: 168 US restaurant photos, items and fields hand-labeled by us
(`labels/srd`, D24), CER against the dataset's transcriptions. No classic configuration wins everywhere:
EasyOCR is better on CORD and on SRD totals, Tesseract on SRD items.

## Setup

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
source .venv/bin/activate

# Tesseract (only if it is not on PATH): project-local install
mkdir -p tools/mamba && curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xj -C tools/mamba bin/micromamba
MAMBA_ROOT_PREFIX=$PWD/tools/mamba tools/mamba/bin/micromamba create -y -p $PWD/tools/tess -c conda-forge tesseract
```

`src/common.py` uses `tools/tess/` if it exists, else Tesseract on PATH. EasyOCR is optional and not in
`requirements.txt` (it pulls in PyTorch, ~600 MB): `uv pip install -p .venv/bin/python easyocr`. It is only
needed to run EasyOCR on images that are not in the OCR cache yet.

## Reproduce the results

All commands run from the project root with the venv active.

| Step | Command | Output |
|---|---|---|
| Data | `python src/data.py` | `data/cord/`, `data/srd/` (see `data/README.md`) |
| Rectification (iteration 1) | `python src/rectify.py` | `results/rectify_*.json`, `figures/rectify/` |
| Preprocessing sweep (iteration 2) | `python src/preprocess.py` (~12 min) | `results/preprocess_sweep.md/.csv`, `results/preprocess_best.json` |
| Ablation table, all iterations | `SPLITSNAP_EASYOCR=1 python src/evaluate.py --workers 1` | `results/summary.md/.csv`, `results/predictions/<config>/` |
| Iterations 9-11 (discounts, digit re-read, rectification v2): setup, validation, test table | `bash scripts/run_iterations.sh [--easyocr]` (see `--help`; sizes workers to the machine) | `results/logs/run_iterations.txt`, `results/logs/iterations_val.txt`, `results/iterations_best.json`, `results/summary.md` |
| VLM reference | `python src/vlm_baseline.py` | `results/vlm_summary_gemini-3.5-flash.md`, `results/predictions/VLM gemini-3.5-flash/` |
| Failure analysis | `python src/failures.py` | `results/failures.md`, `figures/rectify_failures/` |
| Figures | `python src/figures.py`, then run `notebooks/results.ipynb` | `figures/`, `figures/results/` |
| Bill-splitting demo | `jupyter notebook notebooks/demo.ipynb` | |
| Tests | `python -m pytest -q` | |

- OCR output is cached in `data/cache/ocr/`, so a re-run of `evaluate.py` takes seconds. `--no-cache` recomputes everything (~25 min with Tesseract, longer with EasyOCR). Without `SPLITSNAP_EASYOCR=1` the EasyOCR rows are skipped.
- The VLM needs `GEMINI_API_KEY` in the environment or in `.env` (gitignored). Answers are cached in `data/cache/vlm/`; `python src/vlm_baseline.py --score-only` re-scores them **without calling the API**.
- `src/dev/` holds the scripts used to choose settings on the validation splits only (logs in `results/logs/`).

## Demo app

    streamlit run src/demo/app.py

Pick an evaluation receipt (SRD test, CORD test) or upload / take a photo, and a pipeline configuration.
The Verification tab shows the receipt next to its editable items and amounts with the three-state checksum, and a
dropdown with the pipeline stages as thumbnails (receipt detection, rectification, preprocessing, OCR word boxes).
Next leads to Splitting (click who had each item; one card per person). For dataset receipts, Compare shows the pipeline
next to the hand label / ground truth and the cached Gemini answer (no API call). EasyOCR configurations
appear only if EasyOCR is installed. The theme is in `.streamlit/config.toml`.

## SRD labeling

SRD has transcriptions but no item or field labels, so all 198 receipts were labeled by hand from the photos.
Rules: `labels/GUIDE.md` (version 2, with order-level discounts).

| Step | Command | Output |
|---|---|---|
| Drafts from the transcriptions | `python src/labeling/prefill.py` | `labels/srd_prefill/` (local, not committed) |
| Label in the browser | `streamlit run src/labeling/app.py` | `labels/srd/NNNN.json` |
| Check labels and sums | `python src/labeling/check_labels.py` | printed report |
| Blind relabel for self-agreement | `streamlit run src/labeling/app.py -- --out labels/srd_relabel --no-prefill`, then `python src/labeling/check_labels.py --compare labels/srd_relabel` | printed agreement |

App shortcuts: ⌘ Enter save and next, ⌘ ⇧ Enter save as flagged, ⌘ ⇧ ← / → previous and next receipt.

## Code map
- `src/common.py`: paths, Tesseract location, number and text normalization
- `src/data.py`: download and load CORD v2 and SRD, CORD label conversion, SRD split, SRD hand labels
- `src/rectify.py`: receipt detection, warp, oracle warp, corner metrics (iteration 1)
- `src/preprocess.py`: preprocessing options and sweep (iteration 2)
- `src/ocr.py`: Tesseract and EasyOCR wrappers (iteration 4)
- `src/parse_regex.py`: baseline line-regex parser
- `src/parse_layout.py`: layout parser: rows from word boxes (iteration 3), OCR-error tolerance (5), payment-line filter (7)
- `src/pipeline.py`: switchable stages, configurations, OCR cache, three-state checksum (8)
- `src/metrics.py`, `src/evaluate.py`: scoring and the ablation table
- `src/vlm_baseline.py`: Gemini reference (iteration 6)
- `src/failures.py`, `src/figures.py`: failure analysis and figures
- `src/labeling/`: labeling app, drafts, label checker
- `src/demo/`: demo app (`app.py`) and its Streamlit-free logic (`core.py`: bill split, overlays, references)
- `tests/`: pytest suite (pipeline API, demo logic, demo app via Streamlit's AppTest)

## Datasets
- CORD v2, `naver-clova-ix/cord-v2` on Hugging Face: test split for reporting, validation split for development.
- SRD: labeled ExpressExpense restaurant receipts, Zenodo record 13688441. Auad, Alves, Kakizaki, Reis, Silva, "A Filtering and Image Preparation Approach to Enhance OCR for Fiscal Receipts", SIBGRAPI 2024. 30 images for development, 168 for reporting.

## Use of generative AI (course disclosure)
- Most of the code, results, figures and documentation were produced by an AI coding agent (Claude Code, Claude Opus 5.5) working from our written brief and instructions, and reviewed by us: everything under `src/`, `results/`, `figures/`, `notebooks/` (`demo.ipynb` by a Claude Sonnet subagent), this README, `DECISIONS.md`, `TODOS.md`, `labels/GUIDE.md` and the first draft of the midterm report. The original brief and the agent's run log are in the git history (`TASK.md`, `LOG.md`, removed in the Nov 27 cleanup).
- The SRD hand labels (`labels/srd/`) were made by us, from the photos, in the labeling app. Model predictions were never shown while labeling.
- Gemini 3.5 Flash is used only as a reference baseline (`src/vlm_baseline.py`). No LLM or VLM is used inside the classic pipeline.
- Judgement calls written by the agent that we should check: the cause notes in `src/failures.py` (`MANUAL_NOTES`) and the "Why / Tradeoffs / Alternatives" paragraphs in `DECISIONS.md`.
