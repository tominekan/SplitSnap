"""Midterm iterations on top of the best classic pipeline (EasyOCR + rectify + layout parser v2).

    python src/midterm_eval.py            # validation only (used to choose settings)
    python src/midterm_eval.py --test     # also the test splits, run once after the choices are fixed

Uses cached OCR only (data/cache/ocr), so it runs in seconds. Reports:
  * SRD item P/R/F1 and field accuracy against our hand labels (labels/srd, guide v2), the first
    item-level measurement on US receipts; the VLM reference is scored on the same receipts;
  * iteration 7, payment-line filter: parser v2 vs fuzzy keywords vs no items after the total vs both;
  * iteration 8, three-state checksum: pass / fail / could not check, with a subtotal derived from the
    items when it was not read, scored by how well each verdict predicts a correct total.
Writes results/midterm_iterations.md (and a log in results/logs/).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, RESULTS, ROOT  # noqa: E402
from data import load_cord, load_srd, srd_split, srd_total_from_text  # noqa: E402
from metrics import match_items, prf, same_amount  # noqa: E402
from parse_layout import parse_layout  # noqa: E402
from pipeline import best_preprocess, checksum  # noqa: E402

EASYOCR_KEY = "easyocr@1600"
VARIANTS = ["none", "fuzzy", "after_total", "both"]
VARIANT_NAMES = {"none": "parser v2 (iteration 5)", "fuzzy": "+ fuzzy payment keywords",
                 "after_total": "+ no items after the total", "both": "+ both (payment filter)"}
VLM = RESULTS / "predictions" / "VLM gemini-3.5-flash"


def cached_ocr(dataset, rid):
    """OCR output of the best classic config (EasyOCR, our rectification, no preprocessing)."""
    _, psm = best_preprocess()
    key = json.dumps([dataset, rid, "ours", None, psm, EASYOCR_KEY], sort_keys=True)
    path = CACHE / "ocr" / (hashlib.md5(key.encode()).hexdigest() + ".json")
    if not path.exists():
        raise FileNotFoundError(f"no cached EasyOCR output for {dataset} {rid}")
    return json.loads(path.read_text())


def checksum3(r, rel_tol=0.005):
    """Three-state checksum: 'pass', 'fail' or 'unchecked'. A missing subtotal is derived from the items,
    so the identity becomes items + tax + tip = total; with no total, or no subtotal and no items, the
    receipt cannot be checked and is flagged for review instead of passing silently."""
    if r["total"] is None:
        return "unchecked"
    items_sum = sum(i["price"] for i in r["items"]) if r["items"] else None
    sub = r["subtotal"] if r["subtotal"] is not None else items_sum
    if sub is None:
        return "unchecked"
    tol = rel_tol * abs(r["total"])
    items_ok = items_sum is None or r["subtotal"] is None or abs(items_sum - r["subtotal"]) <= tol
    total_ok = abs(sub - (r.get("discount") or 0) + (r["tax"] or 0) + (r["tip"] or 0) - r["total"]) <= tol
    return "pass" if items_ok and total_ok else "fail"


def item_scores(preds, gts):
    tp = n_p = n_g = 0
    for rid, g in gts.items():
        p = preds[rid]
        tp, n_p, n_g = tp + len(match_items(p["items"], g["items"])), n_p + len(p["items"]), n_g + len(g["items"])
    return prf(tp, n_p, n_g)


def field_acc(preds, gts, f):
    ids = [i for i, g in gts.items() if g.get(f) is not None]
    return (sum(same_amount(preds[i][f], gts[i][f]) for i in ids) / len(ids) if ids else float("nan")), len(ids)


def checksum_report(preds, true_total):
    """How well the checksum verdict predicts a correct total. true_total: id -> labeled total."""
    rows = {}
    for name, fn in [("old (pass / no verdict)", lambda r: "pass" if checksum(r) else
                      ("fail" if checksum(r) is False else "unchecked")), ("three-state", checksum3)]:
        v = {i: fn(preds[i]) for i in true_total}
        ok = {i: same_amount(preds[i]["total"], t) for i, t in true_total.items()}
        n = len(v)
        cnt = {s: sum(x == s for x in v.values()) for s in ["pass", "fail", "unchecked"]}
        pass_ok = sum(ok[i] for i, x in v.items() if x == "pass")
        flagged = [i for i, x in v.items() if x != "pass"]
        wrong = [i for i in v if not ok[i]]
        rows[name] = {"pass": cnt["pass"] / n, "fail": cnt["fail"] / n, "unchecked": cnt["unchecked"] / n,
                      "pass_precision": pass_ok / cnt["pass"] if cnt["pass"] else float("nan"),
                      "wrong_caught": sum(i in flagged for i in wrong) / len(wrong) if wrong else float("nan"),
                      "n": n, "n_wrong": len(wrong)}
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="also score the test splits (run once)")
    a = ap.parse_args()

    recs = load_srd()
    val, test = srd_split(recs)
    split = {r["id"]: "validation" for r in val} | {r["id"]: "test" for r in test}
    labels = {}
    for f in sorted((ROOT / "labels" / "srd").glob("*.json")):
        lab = json.loads(f.read_text())
        if lab["status"] == "done":
            labels[lab["id"]] = lab
    lab_val = {i: l for i, l in labels.items() if split[i] == "validation"}
    lab_test = {i: l for i, l in labels.items() if split[i] == "test"}

    def parse_all(dataset, ids, variant, currency):
        out = {}
        for i in ids:
            o = cached_ocr(dataset, i)
            r = parse_layout(o["words"], currency, raw_text=o["text"], payment_filter=variant)
            out[i] = r
        return out

    L = ["# Midterm iterations", "",
         "Generated by `python src/midterm_eval.py --test`. All rows use the cached OCR of the best classic "
         "configuration (EasyOCR, our rectification, no preprocessing), so only the parser and checksum change. "
         f"SRD labels: {len(lab_val)} validation and {len(lab_test)} test receipts hand-labeled under "
         "`labels/GUIDE.md` v2. Settings were chosen on validation; test was run once.", ""]

    sets = [("SRD validation (hand labels)", lab_val)] + ([("SRD test (hand labels)", lab_test)] if a.test else [])
    for title, gts in sets:
        L += [f"## {title}, {len(gts)} receipts, {sum(len(g['items']) for g in gts.values())} items", "",
              "| config | item P | item R | item F1 | subtotal acc | tax acc | total acc |", "|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            preds = parse_all("srd", gts, v, "USD")
            p, r, f1 = item_scores(preds, gts)
            accs = [field_acc(preds, gts, f)[0] for f in ["subtotal", "tax", "total"]]
            L.append(f"| {VARIANT_NAMES[v]} | {p:.3f} | {r:.3f} | **{f1:.3f}** | " + " | ".join(f"{x:.3f}" for x in accs) + " |")
        vlm = {i: json.loads((VLM / "srd" / f"{i}.json").read_text()) for i in gts if (VLM / "srd" / f"{i}.json").exists()}
        if len(vlm) == len(gts):
            p, r, f1 = item_scores(vlm, gts)
            accs = [field_acc(vlm, gts, f)[0] for f in ["subtotal", "tax", "total"]]
            L.append(f"| VLM reference (Gemini 3.5 Flash) | {p:.3f} | {r:.3f} | **{f1:.3f}** | " + " | ".join(f"{x:.3f}" for x in accs) + " |")
        else:
            L.append(f"| VLM reference | not run on validation ({len(vlm)}/{len(gts)} receipts) | | | | | |")
        L.append("")

    if a.test:
        cord = {r["id"]: r["gt"] for r in load_cord("test")}
        srd_text = {r["id"]: r["text"] for r in test if r["text"]}
        srd_tot = {i: t for i, t in ((i, srd_total_from_text(x)) for i, x in srd_text.items()) if t is not None}
        L += ["## Full test splits (same metrics as the proposal table)", "",
              "| config | CORD item P | CORD item R | CORD item F1 | CORD total acc | SRD total acc (146) |",
              "|---|---|---|---|---|---|"]
        for v in VARIANTS:
            cp = parse_all("cord", cord, v, "IDR")
            sp = parse_all("srd", srd_tot, v, "USD")
            p, r, f1 = item_scores(cp, cord)
            ct = field_acc(cp, cord, "total")[0]
            st = sum(same_amount(sp[i]["total"], t) for i, t in srd_tot.items()) / len(srd_tot)
            L.append(f"| {VARIANT_NAMES[v]} | {p:.3f} | {r:.3f} | **{f1:.3f}** | {ct:.3f} | {st:.3f} |")
        L.append("")

    # iteration 8: checksum verdicts on the chosen parser, validation then test
    best = "both"
    chk_sets = [("SRD validation (hand-labeled totals)", lab_val, "srd", "USD")]
    if a.test:
        chk_sets += [("SRD test (hand-labeled totals)", lab_test, "srd", "USD"),
                     ("CORD test", {i: {"total": g["total"]} for i, g in cord.items() if g["total"] is not None}, "cord", "IDR")]
    L += [f"## Checksum verdicts (parser: {VARIANT_NAMES[best]})", "",
          "*pass precision* = share of passing receipts whose total is right; *wrong caught* = share of receipts "
          "with a wrong total that are flagged (fail or could not check) instead of passing.", "",
          "| set | checksum | pass | fail | could not check | pass precision | wrong caught |", "|---|---|---|---|---|---|---|"]
    for title, gts, ds, cur in chk_sets:
        preds = parse_all(ds, gts, best, cur)
        tt = {i: g["total"] for i, g in gts.items() if g.get("total") is not None}
        for name, m in checksum_report(preds, tt).items():
            L.append(f"| {title} (n={m['n']}, {m['n_wrong']} wrong totals) | {name} | {m['pass']:.2f} | {m['fail']:.2f} | "
                     f"{m['unchecked']:.2f} | {m['pass_precision']:.2f} | {m['wrong_caught']:.2f} |")
    L.append("")

    md = "\n".join(L) + "\n"
    if a.test:
        (RESULTS / "midterm_iterations.md").write_text(md)
        (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
        (RESULTS / "logs" / "midterm_iterations.txt").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
