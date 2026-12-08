# SplitSnap TODOs

Tracks the plan from the proposal (Oct 9, 2026). Tick a box when the work is merged **and** measured.
Owner in brackets. Targets for the final report: **CORD item F1 ≥ 0.65**, **SRD total accuracy ≥ 0.75**, and a checksum that reliably flags receipts for review.

Last updated: Nov 27, 2026

## Where we are

| Metric (test split) | B0 | Best classic now | Target | VLM reference |
|---|---|---|---|---|
| CORD item F1 | 0.213 | 0.523 (EasyOCR) | 0.65 | 0.934 |
| CORD total accuracy | 0.126 | 0.474 (EasyOCR) | | 0.989 |
| SRD item F1 (hand labels, 168 receipts) | 0.483 | 0.609 (Tesseract) | | 0.913 |
| SRD total accuracy (hand labels) | 0.232 | 0.571 (EasyOCR) | 0.75 | 0.964 |
| SRD CER (lower is better) | 0.393 | 0.245 (Tesseract) | | 0.105 |

No single classic configuration is best everywhere: EasyOCR wins on CORD and on SRD totals, Tesseract on SRD items (D24).

Plots: `notebooks/results.ipynb` (also saved to `figures/results/`).

---

## Done

### Proposal: baseline and five iterations (Oct 9) [All]
- [x] Datasets: CORD v2 (validation for development, 100 test receipts) and SRD (30 validation, 168 test)
- [x] Metrics: item P/R/F1, field accuracy, checksum pass rate, SRD CER, SRD total accuracy, corner IoU and error
- [x] B0 baseline: Tesseract on the raw photo + regex parser
- [x] Iteration 1: rectification (mask + Otsu/Canny fallbacks, 6% margin, plausibility check, crop fallback)
- [x] Iteration 2: preprocessing sweep (144 combinations; denoise, upscale, CLAHE, deskew, Sauvola)
- [x] Iteration 3: layout-aware parser (word boxes grouped into rows)
- [x] Iteration 4: EasyOCR (single process, 1600 px cap, no preprocessing)
- [x] Iteration 5: parser v2, robust to OCR errors (`$` misreads, broken keywords, split prices, arithmetic tie-break)
- [x] Oracle-corner reference runs (headroom for a better corner detector)
- [x] Checksum stage (items = subtotal, subtotal + tax + tip = total, within 0.5%)
- [x] Bill-splitting demo notebook (`notebooks/demo.ipynb`)
- [x] Failure analysis and slide figures
- [x] LOG.md and DECISIONS.md

### Since the proposal
- [x] VLM reference baseline (Gemini 3.5 Flash) on all CORD and SRD test receipts, scored the same way (`src/vlm_baseline.py`, `results/vlm_summary_gemini-3.5-flash.md`)
- [x] Finding: some SRD transcriptions are garbled (e.g. receipt 1045), which inflates CER, so the text references aren't fully reliable
- [x] SRD labeling tooling: labeling guide (`labels/GUIDE.md`), drafts from the transcriptions, Streamlit labeling app, label checker
- [x] Results notebook with F1, CER and all assessments (`notebooks/results.ipynb`)
- [x] All 198 SRD receipts hand-labeled (guide v2, with discounts); classic pipeline and VLM re-scored on them (D24)
- [x] Iteration 7: payment-line filter in the layout parser (D22)
- [x] Iteration 8: three-state checksum: pass / fail / could not check (D23)
- [x] Midterm report (`docs/reports/midterm_report.docx`)

---

## In progress / overdue

### Hand-label SRD receipts (planned Oct 12–18, finished Nov 27) [Tomi]
- [x] Label the 30 validation receipts first
- [x] Label all 168 test receipts (198 total)
- [x] Re-score the classic pipeline and the VLM on the new labels
- [x] Add SRD item F1 and field accuracy to `src/evaluate.py` using the labels (one results table instead of two)
- [ ] Blind relabel ~20 receipts and report self-agreement
- [ ] Recheck the 6 labels whose sums don't add up (1079, 1108, 1144, 1156, 1171, 1192): printed that way, or a typo?

### Findings from the hand labels (Nov 27)
- [ ] OCR engine: EasyOCR is best on CORD but much worse than Tesseract on SRD items (F1 0.44 vs 0.61). Decide per dataset, or find out why (it misses more prices and garbles more names)
- [ ] VLM counts the handwritten tip as the tip and adds it to the total (3 of its 6 wrong totals). Optional: ask for the printed total and handwritten tip separately (needs new API calls)
- [ ] Neither system reads discounts yet (6 test receipts have one)

### Compare other OCR models (planned Oct 19–25) [Connor, Makayla]
- [ ] Run EasyOCR on CORD validation on a GPU (Colab)
- [ ] Try PaddleOCR
- [ ] Try MMOCR
- [ ] Re-tune rectification for the chosen engine
- [ ] Repeat validation choices on three different validation splits

---

## Up next

### Corner detection and layout (Oct 26 – Nov 8) [Makayla, Tomi]
- [x] Hough-line quadrilateral candidates (fallback when v1 finds no quad, D27): helps SRD, but wrong quads on 4 CORD images cost CORD F1 0.03
- [ ] Guard the Hough fallback (frame coverage, edge support vs the whole image) so it stops breaking the CORD images v1 leaves alone
- [ ] Score candidate quads instead of taking the largest (tried on SRD val, worse than v1's first quad; see D27)
- [x] Looser plausibility check so more photos are warped (D27; 85 deg chosen, SRD photos warped 34 -> 53 of 168)
- [ ] Learned corner model trained on SRD corners
- [ ] Dewarping for curled paper
- [ ] Goal: close the oracle gap (SRD CER 0.245 → 0.178 with labeled corners)
- [ ] Parse two-row items (name on one line, price on the next)
- [ ] Train LayoutLMv3 on CORD's 800 training receipts
- [ ] Donut as a learned reference point

### Remaining digit errors
- [x] Re-read each row's price box with a digits-only OCR pass (D26; neutral within noise, doubles OCR time)
- [ ] Checksum-guided correction over alternative readings of low-confidence digits

### Parser and checksum fixes (from the demo)
- [x] Payment-line filter in the layout parser, with fuzzy matching so misread labels (e.g. "CG") are caught (the regex parser has an exact keyword list only)
- [x] Three-state checksum: pass / fail / could not check (now it returns nothing when the subtotal is missing)
- [x] Derive a missing subtotal from the items, or from total − tax − tip

### Discounts (labels done; pipeline next)
- [x] Labeling: `discount` field for order-level discounts, item discounts and comps as negative items (guide v2)
- [x] Layout parser reads discount lines instead of skipping them: minus signs, `($12.00)`, fuzzy keywords; ignore 0.00 (D25)
- [x] Checksum: subtotal − discount + tax + tip = total (D23)
- [ ] Splitter: item discounts go to that item's owner(s); order discount split in proportion to each person's subtotal
- [ ] `discount` field accuracy in the metrics (code written, SRD only); read CORD's discount fields in the conversion

### Splitting interface (Nov 9–20) [Connor]
- [ ] Interface: shared items, editable fields
- [ ] User-set tip, replacing the fixed 18%: no tip by default when the receipt shows none, with any assumption shown on screen
- [ ] Split-error metric (how far each person's share is from the true split)
- [ ] Confidence flags in the interface (receipts that need a manual check)

---

## Deadlines
- [x] Oct 9: Proposal
- [ ] Oct 26: TA progress meeting (pipeline + VLM baseline, metrics and datasets, one change and why)
- [x] Nov 20: Midterm report (iterations 6 VLM, 7 payment filter, 8 three-state checksum)
- [ ] Nov 21 – Dec 6: Robustness fixes and live demo
- [ ] Dec 6: Final Project Day
- [ ] Dec 10: Final report, demo video and code release

## Housekeeping
- [x] Commit the VLM baseline, labeling tools, labels, results notebook and TODOS.md
- [x] Add `google-genai` to `requirements.txt`
- [ ] Rotate the Gemini API key (it was printed in a terminal session)
- [x] Repo cleanup (Nov 27): outdated docs removed, `docs/reports/`, README rewritten, one evaluation script, pinned requirements, drafts no longer tracked
