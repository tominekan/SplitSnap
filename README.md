# SplitSnap

CIS 5810 final project. Take a photo of a restaurant receipt, read the items, subtotal, tax, tip and total,
and split the bill between friends.

We built a classic computer-vision pipeline and improved it one step at a time, measuring each step:

1. Find the receipt in the photo and flatten it (rectification)
2. Clean up the image (contrast, denoising, binarization)
3. Read the text with OCR (Tesseract or EasyOCR)
4. Turn the text into items and totals with rules (the parser)
5. Check that the numbers add up (the checksum)

For comparison, we also score a vision-language model (Gemini 3.5 Flash) on the same receipts.

## Results

Test splits. CORD is 100 Indonesian receipts; SRD is 168 photos of US restaurant receipts that we labeled by hand.

| Pipeline | CORD item F1 | CORD total | SRD item F1 | SRD total | SRD CER ↓ |
|---|---|---|---|---|---|
| Starting point: Tesseract on the raw photo, simple regex parser | 0.207 | 0.126 | 0.481 | 0.232 | 0.393 |
| Tesseract + rectify + preprocess + layout parser | 0.460 | 0.326 | 0.619 | 0.536 | 0.247 |
| Same, + discounts, digit re-read, rectification v2 (iterations 9–11) | 0.432 | 0.295 | **0.634** | 0.560 | 0.253 |
| EasyOCR + rectify + layout parser | **0.523** | **0.474** | 0.441 | **0.571** | 0.250 |
| Tesseract pipeline with hand-labeled receipt corners (upper bound) | 0.453 | 0.326 | 0.709 | 0.565 | 0.178 |
| Gemini 3.5 Flash (reference) | 0.934 | 0.989 | 0.913 | 0.964 | 0.105 |

"Total" is the share of receipts where the total is read correctly. CER is the character error rate of the OCR text.

What the table shows:

- No single classic pipeline wins everywhere. EasyOCR is better on CORD, Tesseract on SRD items.
- Gemini is far ahead of every classic pipeline.
- Flattening the receipt is the biggest remaining gain for the classic pipeline: with perfect corners, SRD item F1 goes from 0.62 to 0.71.

The full table, with confidence intervals and every iteration, is in [results/summary.md](results/summary.md).
The Tesseract rows there come from a Linux run, so they differ by up to 0.02 from older numbers in the midterm report.

## The iterations

| # | Change | Details |
|---|---|---|
| 1 | Find and flatten the receipt | D12 |
| 2 | Image preprocessing, settings chosen on validation | D13 |
| 3 | Layout parser: group words into rows by position | D14 |
| 4 | EasyOCR as a second OCR engine | D20 |
| 5 | Parser tolerates common OCR mistakes | D21 |
| 6 | Gemini reference baseline | D08 |
| 7 | Ignore payment lines (card, cash, change) | D22 |
| 8 | Checksum says pass, fail, or "couldn't check" | D23 |
| 9 | Read discount and coupon lines | D25 |
| 10 | Re-read every number with digits-only OCR | D26 |
| 11 | Rectification v2: fallback detector, warp more photos | D27 |

Iterations 9–11 made no significant difference: 9 helps the checksum, 10 is neutral, and 11 helps SRD but hurts CORD.
[DECISIONS.md](DECISIONS.md) explains every decision and the evidence for it (D01–D27).
[TODOS.md](TODOS.md) has the plan and what's next.

## Setup

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python -r requirements.txt
source .venv/bin/activate
python src/data.py          # downloads CORD and SRD into data/
```

Tesseract: we use version 5.5.3, installed inside the project so results match (D02). On an Apple Silicon Mac:

```bash
mkdir -p tools/mamba
curl -Ls https://micro.mamba.pm/api/micromamba/osx-arm64/latest | tar -xj -C tools/mamba bin/micromamba
MAMBA_ROOT_PREFIX=$PWD/tools/mamba tools/mamba/bin/micromamba create -y -p $PWD/tools/tess -c conda-forge tesseract=5.5.3
```

For other platforms, replace `osx-arm64` with `osx-64`, `linux-64` or `linux-aarch64`.
The code uses `tools/tess/` if it exists, and otherwise the `tesseract` on your PATH.

EasyOCR is optional because it installs PyTorch (about 1 GB): `uv pip install -p .venv/bin/python easyocr`.

Shortcut: `bash scripts/run_iterations.sh` does the setup above (venv, packages, Tesseract, data) and then runs
iterations 9–11. See [INSTRUCTIONS.md](INSTRUCTIONS.md).

## Try the demo

```bash
streamlit run src/demo/app.py
```

Pick a receipt from the test sets or upload your own photo, then pick a pipeline. The app shows:

- the items and amounts it read, editable, with the checksum result
- each pipeline stage (detection, flattening, preprocessing, OCR boxes)
- a splitting screen: click who had each item
- for test receipts, a comparison with our hand label and Gemini's answer

There is also a notebook version: `notebooks/demo.ipynb`.

## Reproduce the results

Run everything from the project root with the venv active.

| What | Command | Writes |
|---|---|---|
| Rectification (iteration 1) | `python src/rectify.py` | `results/rectify_*.json`, `figures/rectify/` |
| Preprocessing sweep (iteration 2), ~12 min | `python src/preprocess.py` | `results/preprocess_best.json` |
| Full results table | `SPLITSNAP_EASYOCR=1 python src/evaluate.py --workers 1` | `results/summary.md`, `results/predictions/` |
| Iterations 9–11, start to finish | `bash scripts/run_iterations.sh` | `results/iterations_best.json`, `results/summary.md` |
| Gemini reference | `python src/vlm_baseline.py` | `results/vlm_summary_gemini-3.5-flash.md` |
| Failure analysis | `python src/failures.py` | `results/failures.md` |
| Figures | `python src/figures.py`, then `notebooks/results.ipynb` | `figures/` |
| Tests | `python -m pytest -q` | |

Good to know:

- **OCR results are cached** in `data/cache/ocr/`, so re-running `evaluate.py` takes seconds.
  `--no-cache` recomputes everything (about 25 minutes with Tesseract). Leave out `SPLITSNAP_EASYOCR=1` to skip the EasyOCR rows.
- **Gemini** needs `GEMINI_API_KEY` in your environment or in `.env`. Its answers are cached in
  `data/cache/vlm/`, and `python src/vlm_baseline.py --score-only` re-scores them without calling the API.
- **Settings are chosen on validation data only.** The scripts that do this are in `src/dev/`; their logs are in `results/logs/`.
- **GitHub Actions** can run iterations 9–11 too: Actions → "SplitSnap iterations 9-11" → Run workflow.
  Results come back as a downloadable archive.

## Labeling SRD

SRD comes with OCR transcriptions but no item labels, so we labeled all 198 receipts by hand from the photos.
The rules are in [labels/GUIDE.md](labels/GUIDE.md).

| What | Command |
|---|---|
| Make drafts from the transcriptions | `python src/labeling/prefill.py` |
| Label in the browser | `streamlit run src/labeling/app.py` |
| Check that labels add up | `python src/labeling/check_labels.py` |
| Blind relabel, to measure agreement | `streamlit run src/labeling/app.py -- --out labels/srd_relabel --no-prefill`, then `python src/labeling/check_labels.py --compare labels/srd_relabel` |

Shortcuts in the app: ⌘ Enter saves and moves on, ⌘ ⇧ Enter saves as flagged, ⌘ ⇧ ← / → go to the previous or next receipt.

## Where things are

| Path | What |
|---|---|
| `src/data.py` | Download and load the datasets, convert labels, the SRD split |
| `src/rectify.py` | Find and flatten the receipt; corner metrics |
| `src/preprocess.py` | Image cleanup options and the sweep |
| `src/ocr.py` | Tesseract and EasyOCR, plus the digits-only re-read |
| `src/parse_regex.py` | Starting-point parser (one regex per line) |
| `src/parse_layout.py` | Layout parser: rows, OCR-error tolerance, payment lines, discounts |
| `src/pipeline.py` | Ties the stages together; configurations, OCR cache, checksum |
| `src/metrics.py`, `src/evaluate.py` | Scoring and the results table |
| `src/vlm_baseline.py` | Gemini reference |
| `src/failures.py`, `src/figures.py` | Failure analysis and plots |
| `src/common.py` | Paths, Tesseract location, number parsing |
| `src/dev/` | Choosing settings on the validation splits |
| `src/demo/` | Demo app (`app.py`) and its logic (`core.py`) |
| `src/labeling/` | Labeling app and label checks |
| `scripts/run_iterations.sh` | One-command setup and run of iterations 9–11 |
| `tests/` | pytest suite |
| `results/`, `figures/` | Outputs |
| `docs/reports/` | Course reports |

## Datasets

- **CORD v2** (`naver-clova-ix/cord-v2` on Hugging Face). We report on the test split and develop on the validation split.
- **SRD**, the labeled ExpressExpense restaurant receipts (Zenodo record 13688441), from Auad, Alves, Kakizaki, Reis
  and Silva, "A Filtering and Image Preparation Approach to Enhance OCR for Fiscal Receipts", SIBGRAPI 2024.
  We use 30 images for development and 168 for reporting.

## Use of generative AI (course disclosure)

- **Code and docs:** Most of the code, results, figures and documentation were written by an AI coding agent
  (Claude Code, Claude Opus 5.5) from our instructions, and reviewed by us. That covers `src/`, `scripts/`, `results/`,
  `figures/`, `notebooks/` (`demo.ipynb` was written by a Claude Sonnet subagent), this README, `DECISIONS.md`,
  `TODOS.md`, `INSTRUCTIONS.md`, `labels/GUIDE.md` and the first draft of the midterm report.
  The original brief and the agent's log are in the git history (`TASK.md` and `LOG.md`, removed on Nov 27).
- **Labels:** We made the SRD hand labels (`labels/srd/`) ourselves, from the photos. Model predictions were never shown while labeling.
- **Gemini:** Gemini is only a reference to compare against. No LLM or VLM is used inside the classic pipeline.
- **Still to check:** The agent wrote two kinds of judgment calls that we still need to check: the failure notes in
  `src/failures.py` (`MANUAL_NOTES`) and the "Why / Tradeoffs / Alternatives" parts of `DECISIONS.md`.
