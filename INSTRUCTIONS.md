# Running iterations 9–11

These steps run three new pipeline iterations and produce their results. One script does all of it:
installing, choosing settings, and building the results table.

| Iteration | What it changes |
|---|---|
| 9 | **Discounts**: discount and coupon lines are read instead of skipped |
| 10 | **Digits-only re-read**: every number is read a second time, with only digits allowed |
| 11 | **Rectification v2**: better receipt detection, and more photos flattened instead of just cropped |

You don't need to change any code. Details are in `DECISIONS.md` (D25–D27).

## What you need

- macOS or Linux (on Windows, use WSL)
- `git`, `bash` and `curl`
- About 3 GB of free disk space (6 GB with `--easyocr`)
- An internet connection for the first run (packages and datasets download automatically)
- Ideally 8+ CPU cores and 16+ GB of RAM. The script sizes itself to your machine, so more cores means a faster run.

You do **not** need to install Python packages or Tesseract yourself. The script puts everything inside the project
folder (`.venv/`, `tools/`, `data/`) and changes nothing else on your system. The one exception: if
neither `uv` nor Python 3.12 is installed, it installs `uv` into `~/.local/bin`.

## Steps

### 1. Get the code

```bash
git clone https://github.com/tominekan/SplitSnap.git   # skip if you already have it
cd SplitSnap
git checkout demo-app
git pull
```

### 2. Run the script

```bash
bash scripts/run_iterations.sh
```

That's it. It runs these steps in order and prints a timestamped header for each one:

1. Detects your CPU count and memory and picks how many images to process in parallel
2. Creates the Python environment and installs the packages
3. Installs Tesseract 5.5.3 (the version the earlier results used)
4. Downloads the two datasets (CORD and SRD), first run only
5. Runs the unit tests
6. **Validation:** tries each iteration's options on the validation receipts and picks the best
7. **Test:** builds the full results table on the test receipts, re-running the earlier rows on your machine too

**Expected time** on a 16-core machine: about 30 minutes, plus the first-time downloads. You can leave it
running; nothing needs your input.

### 3. (Optional) Include the EasyOCR rows

EasyOCR is the second OCR engine. Its rows take longer and install PyTorch (about 1 GB). If you have time:

```bash
bash scripts/run_iterations.sh --easyocr
```

With an NVIDIA GPU, use `--easyocr-gpu` instead to run it on the GPU.

If you already ran step 2, this re-uses everything already computed and only adds the EasyOCR work.

### 4. Send the results back

When the script finishes it prints the list of files to commit. Commit and push them:

```bash
git add results/
git commit -m "Results for iterations 9-11"
git push
```

Then let Tomi know it's done. The new rows are at the bottom of the tables in `results/summary.md`:

- `+rectify+preprocess+layout+discounts`: iteration 9
- `+rectify+preprocess+layout+discounts+digits`: iteration 10
- `rectify v2+preprocess+layout+discounts+digits`: iteration 11

## Useful options

| Option | When to use it |
|---|---|
| `--workers 8` | Set the number of parallel processes yourself (e.g. to leave cores free for other work) |
| `--easyocr-workers 2` | Same, for EasyOCR (each one uses about 4 GB of RAM) |
| `--skip-setup` | Re-running after a successful setup; skips installs and downloads |
| `--skip-tests` | The unit tests fail but you want to run the iterations anyway (tell Tomi which test failed) |
| `--system-tesseract` | The Tesseract install step fails and you have Tesseract 5 installed already |
| `--dev-only` | Run only the validation step (quick check that everything works) |
| `--help` | Show all options |

## If something goes wrong

- **Read the log:** the whole run is saved to `results/logs/run_iterations.txt`. Send that file to Tomi.
- **Re-running is safe:** OCR results are cached in `data/cache/ocr/`, so a second run skips work that already
  finished.
- **"Tesseract not found" or the micromamba download fails:** install Tesseract 5 with your package manager
  (`brew install tesseract` or `sudo apt install tesseract-ocr`), then run with `--system-tesseract`.
- **Dataset download fails:** run `.venv/bin/python src/data.py` on its own to see the error. It's usually
  a network issue, and running it again often works.
- **Out of memory / the machine freezes:** run again with fewer workers, e.g. `--workers 4`.
- **Unit tests fail:** this can happen if your Tesseract version differs slightly. Re-run with `--skip-tests` and
  mention it to Tomi.
