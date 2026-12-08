"""Development for iterations 9-11 (DECISIONS.md D25-D27) on the VALIDATION splits only.

    python src/dev/iterations_dev.py --workers 16
      -> results/logs/iterations_val.txt and results/iterations_best.json

Validation data: CORD validation (100 receipts, CORD labels) and SRD validation (30 receipts, hand labels and
transcriptions). Selection score = mean of CORD val item F1 and SRD val item F1 (the split's goal is splitting
by item). Steps, each on top of the previous one's choice:

  9. discounts: parse discount rows (no setting to choose; reported against the same OCR without it).
 10. digits: one extra OCR pass with the digits-only re-read, then every re-read policy is scored on the cached
     OCR (parse only): use the re-read only where the first reading is not a price, or also where its
     confidence is below 50 / 70 / 90.
 11. rectification v2: v1's detection with a Hough-line fallback when it finds no quad, and a looser
     plausibility check (opposite sides within 20%, corner angles within 85, 80, 75 or 65 deg of square) so
     more photos are warped instead of cropped. Also reports SRD val corner IoU.

The chosen digit policy and rectification mode are written to results/iterations_best.json, which
pipeline.get_configs reads for the test-split rows of src/evaluate.py.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import RESULTS  # noqa: E402
from data import load_cord, load_srd, load_srd_labels, srd_split  # noqa: E402
from dev.parser_dev import val_records  # noqa: E402
from metrics import score_cer, score_labeled  # noqa: E402
from pipeline import BEST_ITER_FILE, _ocr_stage, best_preprocess, parse_ocr, run_config  # noqa: E402
from rectify import score_rectification, summarize  # noqa: E402

DIGIT_POLICIES = [None, 50, 70, 90]          # digit_conf values; None = only where the first reading is not a price
RECT_MODES = ["ours", "v2@85", "v2@80", "v2@75", "v2@65"]


class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.f.write(s), self.out.write(s)

    def flush(self):
        self.f.flush(), self.out.flush()


def load_truth():
    val, _ = srd_split(load_srd())
    ids = {r["id"] for r in val}
    return ({r["id"]: r["gt"] for r in load_cord("validation")}, load_srd_labels(ids),
            {r["id"]: r["text"] for r in val if r["text"]})


def ocr_all(cfg, recs, workers):
    """Make sure every record's OCR for this configuration is cached (runs OCR where it is not)."""
    run_config("dev", cfg, recs, workers=workers, save=False)


def score(name, cfg, recs, truth):
    """Parse the cached OCR with cfg and score it; returns the selection score and prints one line."""
    cord_gt, srd_gt, texts = truth
    preds = {}
    for r in recs:
        o = _ocr_stage(r, cfg["rectify"], cfg["pre"], cfg["psm"], cfg.get("engine", "tesseract"), cfg.get("digits", False))
        preds[(r["dataset"], r["id"])] = parse_ocr(o, r["currency"], cfg)
    c, _ = score_labeled({i: preds[("cordval", i)] for i in cord_gt}, cord_gt)
    sp = {i: preds[("srd", i)] for i in srd_gt}
    s, _ = score_labeled(sp, srd_gt)
    cer = score_cer(sp, texts)["CER"]
    sel = (c["item_F1"] + s["item_F1"]) / 2
    print(f"{name:44s} score {sel:.4f} | CORD val F1 {c['item_F1']:.3f} (P {c['item_P']:.3f} R {c['item_R']:.3f}) "
          f"total {c['total_acc']:.3f} pass {c['checksum_pass']:.2f} | SRD val F1 {s['item_F1']:.3f} "
          f"total {s['total_acc']:.3f} disc {s['discount_acc']:.3f} (n={s['discount_n']}) pass {s['checksum_pass']:.2f} "
          f"CER {cer:.3f}", flush=True)
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(RESULTS / "logs" / "iterations_val.txt")
    t0 = time.time()
    pre, psm = best_preprocess()
    recs, truth = val_records(), load_truth()
    print(f"Validation: CORD {len(truth[0])} receipts, SRD {len(truth[1])} hand-labeled ({len(truth[2])} with text); "
          f"preprocessing {json.dumps(pre)}, psm {psm}; workers {a.workers}\n")

    base = dict(rectify="ours", pre=pre, psm=psm, parser="layout")
    print("== Iteration 9: discount parsing (same OCR, parse only)")
    ocr_all(base, recs, a.workers)
    score("+rectify+preprocess+layout (current best)", base, recs, truth)
    disc = {**base, "discounts": True}
    score("+discounts", disc, recs, truth)

    print("\n== Iteration 10: digits-only re-read (one OCR pass, then each policy on cached OCR)")
    ocr_all({**disc, "digits": True}, recs, a.workers)
    best_conf, best_s = None, -1.0
    for conf in DIGIT_POLICIES:
        label = "where the first reading is not a price" + ("" if conf is None else f", or conf < {conf}")
        s = score(f"+digits ({label})", {**disc, "digits": True, "digit_conf": conf}, recs, truth)
        if s > best_s + 1e-9:
            best_conf, best_s = conf, s
    print(f"-> digit policy: {best_conf}")
    dig = {**disc, "digits": True, "digit_conf": best_conf}

    print("\n== Iteration 11: rectification (OCR per mode; 'ours' = v1)")
    srd_val = srd_split(load_srd())[0]
    best_mode, best_s, v1_s = None, -1.0, None
    for mode in RECT_MODES:
        cfg = {**dig, "rectify": mode}
        ocr_all(cfg, recs, a.workers)
        s = score(f"rectify {mode}", cfg, recs, truth)
        rs = summarize(score_rectification(srd_val, mode, a.workers))
        print(f"{'':44s} SRD val corners: IoU {rs['iou_mean_all']:.3f}, raw IoU {rs['raw_iou_mean_all']:.3f}, "
              f"detected {rs['detection_rate']:.2f}, cropped instead of warped {rs['implausible_cropped']}/{rs['n']}")
        if mode == "ours":
            v1_s = s
        elif s > best_s + 1e-9:
            best_mode, best_s = mode, s
    print(f"-> rectification v2 mode: {best_mode}" + ("" if best_s > v1_s else
          "  (NOTE: v1 scored higher on validation; the test row still reports v2, as the iteration)"))

    BEST_ITER_FILE.write_text(json.dumps({
        "digit_conf": best_conf, "rectify": best_mode,
        "chosen_on": "CORD validation + SRD validation, mean item F1 (src/dev/iterations_dev.py)"}, indent=1))
    print(f"\nWrote {BEST_ITER_FILE.relative_to(RESULTS.parent)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
