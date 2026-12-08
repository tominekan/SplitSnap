"""Run every cumulative configuration and write the ablation table.

    python src/evaluate.py              # uses the OCR cache in data/cache/ocr when present
    python src/evaluate.py --no-cache   # recompute all OCR from scratch

    SPLITSNAP_EASYOCR=1 python src/evaluate.py --workers 1   # also the EasyOCR rows (D20)
    SPLITSNAP_EASYOCR=1 python src/evaluate.py --workers 32 --easyocr-workers 4   # bigger machine

Outputs: results/summary.csv, results/summary.md, results/cord_per_receipt_f1.csv,
results/predictions/<config>/..., and a copy of stdout in results/logs/evaluate.txt.

Reporting splits: CORD test (100, nothing was tuned on it); SRD test (168 images). SRD items, fields and
checksum are scored against our hand labels (labels/srd, D24); CER against the dataset's transcriptions
(163 with text). The 30 SRD validation images were used to choose rectification, preprocessing and parser
changes, so they are excluded from every SRD number here.
"""
import argparse
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

from common import CACHE, RESULTS
from data import load_cord, load_srd, load_srd_labels, srd_split
from metrics import score_cer, score_labeled
from pipeline import checksum, dataset_records, get_configs, run_config
from rectify import summarize


class Tee:
    def __init__(self, path):
        self.f, self.out = open(path, "w"), sys.stdout

    def write(self, s):
        self.f.write(s), self.out.write(s)

    def flush(self):
        self.f.flush(), self.out.flush()


def rectify_columns(cfg, srd_test, workers=8):
    """Detection rate / IoU / corner error of the rectification used by this config on SRD test. v1 ('ours')
    reads results/rectify_per_image.json; v2 modes are scored once and saved next to it."""
    if cfg["rectify"] == "none":
        return {}
    if cfg["rectify"] == "oracle":
        return {"SRD_rect_detect": 1.0, "SRD_rect_IoU": 1.0, "SRD_rect_corner_err": 0.0}
    path = RESULTS / ("rectify_per_image.json" if cfg["rectify"] == "ours" else
                      f"rectify_per_image_{cfg['rectify'].replace('@', '_')}.json")
    if not path.exists():
        from rectify import score_rectification
        path.write_text(json.dumps(score_rectification(
            [r for r in load_srd() if r["id"] in srd_test], cfg["rectify"], workers), indent=1))
    rows = [r for r in json.loads(path.read_text()) if r["id"] in srd_test]
    s = summarize(rows)
    return {"SRD_rect_detect": s["detection_rate"], "SRD_rect_IoU": s["iou_mean_all"],
            "SRD_rect_corner_err": s["corner_err_mean_all"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--easyocr-workers", type=int, default=1,
                    help="worker processes for EasyOCR configurations (each loads its own model, ~3 GB)")
    ap.add_argument("--configs", nargs="*", help="subset of configuration names")
    a = ap.parse_args()
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(RESULTS / "logs" / "evaluate.txt")
    if a.no_cache and (CACHE / "ocr").exists():
        shutil.rmtree(CACHE / "ocr")
    if not (RESULTS / "rectify_per_image.json").exists():
        import rectify
        rectify.main()

    cord = load_cord("test")
    cord_gt = {r["id"]: r["gt"] for r in cord}
    srd = load_srd()
    _, srd_test_recs = srd_split(srd)
    srd_test = {r["id"] for r in srd_test_recs}
    texts = {r["id"]: r["text"] for r in srd_test_recs if r["text"]}
    srd_gt = load_srd_labels(srd_test)
    assert len(srd_gt) == len(srd_test), f"only {len(srd_gt)} of {len(srd_test)} SRD test receipts are labeled"
    recs = [r for r in dataset_records() if r["dataset"] == "cord" or r["id"] in srd_test]
    configs = get_configs()
    if a.configs:
        configs = {k: v for k, v in configs.items() if k in a.configs}
    import os
    print(f"Machine: {os.cpu_count()} CPUs; workers {a.workers} (EasyOCR {a.easyocr_workers})")
    print(f"Evaluating {len(configs)} configurations on CORD test ({len(cord)}) and SRD test "
          f"({len(srd_test)} hand-labeled images, {len(texts)} with text for CER)")
    print("Preprocessing / psm from results/preprocess_best.json:", json.dumps(get_configs()["+rectify+preprocess"]))

    rows, per_receipt = [], {}
    for name, cfg in configs.items():
        t = time.time()
        workers = a.easyocr_workers if cfg.get("engine") == "easyocr" else a.workers
        res = run_config(name, cfg, recs, workers=workers)
        cp = {i: res[("cord", i)] for i in cord_gt}
        sp = {i: res[("srd", i)] for i in srd_test}
        c, per = score_labeled(cp, cord_gt)
        s = {**score_labeled(sp, srd_gt)[0], **score_cer(sp, texts)}
        per_receipt[name] = per
        row = {"config": name, **{f"CORD_{k}": v for k, v in c.items()},
               "CORD_rect_fallback": float(np.mean([p["rectify_info"]["fallback"] for p in cp.values()]))
               if cfg["rectify"] != "none" else float("nan"),
               "CORD_runtime_s": float(np.mean([p["runtime_s"] for p in cp.values()])),
               **{f"SRD_{k}": v for k, v in s.items()},
               **rectify_columns(cfg, srd_test, a.workers),
               "SRD_runtime_s": float(np.mean([p["runtime_s"] for p in sp.values()]))}
        rows.append(row)
        print(f"{name:34s} CORD F1 {c['item_F1']:.3f}  total {c['total_acc']:.3f}  | SRD F1 {s['item_F1']:.3f} "
              f"CER {s['CER']:.3f} total {s['total_acc']:.3f}  ({time.time() - t:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "summary.csv", index=False)
    pd.DataFrame(per_receipt).rename_axis("id").to_csv(RESULTS / "cord_per_receipt_f1.csv")
    gt_check = {"CORD": np.mean([checksum(g) == "pass" for g in cord_gt.values()]),
                "SRD": np.mean([checksum(g) == "pass" for g in srd_gt.values()])}
    write_markdown(df, gt_check, len(srd_gt), sum(len(g["items"]) for g in srd_gt.values()), len(texts))
    print(f"Ground-truth checksum pass rate (ceiling): CORD {gt_check['CORD']:.3f}, SRD {gt_check['SRD']:.3f}")
    print("Wrote results/summary.csv and results/summary.md")


def write_markdown(df, gt_check, n_srd, n_srd_items, n_text):
    f = lambda v, d=3: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"
    ci = lambda r, ds: f"**{f(r[ds + '_item_F1'])}** ({f(r[ds + '_item_F1_lo'], 2)}–{f(r[ds + '_item_F1_hi'], 2)})"
    item_cols = ("| config | item P | item R | item F1 (95% CI) | subtotal acc | tax acc | total acc | "
                 "checksum pass | pass precision |")
    L = ["# Ablation table", "",
         "Generated by `python src/evaluate.py` (log: `results/logs/evaluate.txt`). "
         "CORD = test split, 100 receipts, 268 priced items (nothing tuned on it). "
         f"SRD = test split, {n_srd} images, {n_srd_items} items, hand-labeled from the photos (`labels/srd`, DECISIONS.md D24). "
         "Cumulative configurations; *oracle* replaces our rectification with the labelled corners "
         "(SRD corner labels; CORD `roi` where present, 37/100, else no warp). The layout parser includes the "
         "payment-line filter (iteration 7, D22) unless the row says otherwise.", "",
         "Item F1 CI: 95% bootstrap over receipts. Checksum (D23): *pass* = items add up to the subtotal and "
         "subtotal − discount + tax + tip = total, within 0.5%, with a missing subtotal derived from the items; "
         "*pass precision* = share of passing receipts whose total is right. Receipts that do not pass are "
         "flagged for review.", "",
         "## CORD (Indonesian receipts)", "", item_cols + " rect fallback | s/img |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r.config} | {f(r.CORD_item_P)} | {f(r.CORD_item_R)} | {ci(r, 'CORD')} | "
                 f"{f(r.CORD_subtotal_acc)} | {f(r.CORD_tax_acc)} | {f(r.CORD_total_acc)} | {f(r.CORD_checksum_pass, 2)} | "
                 f"{f(r.CORD_checksum_pass_precision, 2)} | {f(r.CORD_rect_fallback, 2)} | {f(r.CORD_runtime_s, 2)} |")
    r0 = df.iloc[0]
    L += ["", f"Field accuracy denominators: subtotal n={int(r0.CORD_subtotal_n)}, tax n={int(r0.CORD_tax_n)}, "
          f"total n={int(r0.CORD_total_n)} (receipts where the field exists). "
          f"Ground-truth labels themselves pass our checksum on {gt_check['CORD']:.0%} of CORD test receipts "
          "(discounts and unlabelled charges), so that is the ceiling for the checksum column.", "",
          "## SRD (US restaurant photos)", "", item_cols + " CER (mean) | CER (median) | s/img |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r.config} | {f(r.SRD_item_P)} | {f(r.SRD_item_R)} | {ci(r, 'SRD')} | "
                 f"{f(r.SRD_subtotal_acc)} | {f(r.SRD_tax_acc)} | {f(r.SRD_total_acc)} | {f(r.SRD_checksum_pass, 2)} | "
                 f"{f(r.SRD_checksum_pass_precision, 2)} | {f(r.SRD_CER)} | {f(r.SRD_CER_median)} | {f(r.SRD_runtime_s, 2)} |")
    L += ["", f"Field accuracy denominators: subtotal n={int(r0.SRD_subtotal_n)}, tax n={int(r0.SRD_tax_n)}, "
          f"total n={int(r0.SRD_total_n)}. Hand labels pass the checksum on {gt_check['SRD']:.0%} of SRD test receipts. "
          f"CER uses the {n_text} transcribed images, on lowercased text with whitespace collapsed and empty lines "
          "dropped (D17).", "",
          f"## SRD order-level discounts (n={int(r0.SRD_discount_n)} labeled receipts)", "",
          "Accuracy of the `discount` field; only the configurations with discount parsing (iteration 9, D25) "
          "fill it.", "", "| config | discount acc |", "|---|---|"]
    L += [f"| {r.config} | {f(r.SRD_discount_acc)} |" for _, r in df.iterrows() if "discounts" in r.config]
    L += ["", "## SRD rectification", "", "| config | detection | IoU | corner error |", "|---|---|---|---|"]
    for _, r in df.iterrows():
        if not np.isnan(r.get("SRD_rect_detect", float("nan"))):
            L.append(f"| {r.config} | {f(r.SRD_rect_detect)} | {f(r.SRD_rect_IoU)} | {f(r.SRD_rect_corner_err)} |")
    L += ["", "Corner error is normalized by the image diagonal. Runtimes are per image, measured while "
          "several images are processed in parallel (one per worker process), so they depend on the machine "
          "and the worker count (`results/logs/evaluate.txt`)."]
    (RESULTS / "summary.md").write_text("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
