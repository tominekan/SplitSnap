"""Scoring functions (DECISIONS.md D15 item matching, D17 metrics, D24 SRD hand labels)."""
import random

import jiwer
import numpy as np
from rapidfuzz import fuzz

from common import normalize_name, normalize_text

NAME_SIM = 0.8   # normalized-name similarity threshold for an item match
AMOUNT_EPS = 0.005


def same_amount(a, b):
    return a is not None and b is not None and abs(a - b) < AMOUNT_EPS


def match_items(pred, gt):
    """Greedy one-to-one matching. A pair matches if prices are equal and the normalized names
    have rapidfuzz ratio >= 0.8. Returns list of (gt_idx, pred_idx, sim)."""
    cands = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            if same_amount(p["price"], g["price"]):
                sim = fuzz.ratio(normalize_name(p["name"]), normalize_name(g["name"])) / 100
                if sim >= NAME_SIM:
                    cands.append((sim, gi, pi))
    used_g, used_p, pairs = set(), set(), []
    for sim, gi, pi in sorted(cands, reverse=True):
        if gi not in used_g and pi not in used_p:
            used_g.add(gi), used_p.add(pi), pairs.append((gi, pi, sim))
    return pairs


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def bootstrap_f1(counts, n_boot=1000, seed=0):
    """95% CI of micro item F1 by resampling receipts. counts: list of (tp, n_pred, n_gt) per receipt."""
    rng, fs = random.Random(seed), []
    for _ in range(n_boot):
        s = [counts[rng.randrange(len(counts))] for _ in counts]
        fs.append(prf(*(sum(c[k] for c in s) for k in range(3)))[2])
    fs.sort()
    return fs[int(0.025 * n_boot)], fs[int(0.975 * n_boot) - 1]


def score_labeled(preds, gts):
    """preds, gts: dicts id -> schema dict (CORD labels, or SRD hand labels). Micro-averaged item P/R/F1
    with a bootstrap 95% CI, field exact match, and checksum verdicts: pass / unchecked rates and pass
    precision (share of passing receipts whose total is right). Also returns per-receipt item F1."""
    counts, per = [], {}
    field_hits = {k: [0, 0] for k in ["subtotal", "discount", "tax", "total"]}  # discount: SRD labels only
    verdicts, total_ok = [], []
    for rid, g in gts.items():
        p = preds[rid]
        m = len(match_items(p["items"], g["items"]))
        counts.append((m, len(p["items"]), len(g["items"])))
        per[rid] = prf(m, len(p["items"]), len(g["items"]))[2] if g["items"] else None
        for k in field_hits:
            if g.get(k) is not None:
                field_hits[k][1] += 1
                field_hits[k][0] += same_amount(p.get(k), g[k])
        verdicts.append(p.get("checksum"))
        total_ok.append(same_amount(p.get("total"), g.get("total")))
    P, R, F = prf(*(sum(c[k] for c in counts) for k in range(3)))
    lo, hi = bootstrap_f1(counts)
    passed = [ok for v, ok in zip(verdicts, total_ok) if v == "pass"]
    out = {"item_P": P, "item_R": R, "item_F1": F, "item_F1_lo": lo, "item_F1_hi": hi,
           "n_items": sum(c[2] for c in counts),
           "checksum_pass": float(np.mean([v == "pass" for v in verdicts])),
           "checksum_unchecked": float(np.mean([v == "unchecked" for v in verdicts])),
           "checksum_pass_precision": float(np.mean(passed)) if passed else float("nan")}
    for k, (h, n) in field_hits.items():
        out[f"{k}_acc"] = h / n if n else float("nan")
        out[f"{k}_n"] = n
    return out, per


def cer(pred_text, gt_text):
    g, p = normalize_text(gt_text), normalize_text(pred_text)
    if not g:
        return float("nan")
    return jiwer.cer(g, p) if p else 1.0


def score_cer(preds, texts):
    """SRD reading quality against the dataset's transcriptions. preds: id -> schema dict; texts: id -> text."""
    cers = [cer(preds[i]["raw_text"], t) for i, t in texts.items()]
    return {"CER": float(np.nanmean(cers)), "CER_median": float(np.nanmedian(cers))}
