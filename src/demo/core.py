"""Pure logic behind the demo app (src/demo/app.py): bill splitting, overlay drawing, the editable
items table <-> pipeline result, and access to the evaluation receipts and their references.

Everything here is independent of Streamlit so tests/test_demo_core.py can cover it.
"""
import json
import math
import sys
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS  # noqa: E402
from data import load_cord, load_srd, load_srd_labels, srd_split  # noqa: E402
from parse_layout import group_rows  # noqa: E402
from pipeline import CHECKSUM_TOL, checksum, dataset_records  # noqa: E402
from preprocess import describe  # noqa: E402

UNASSIGNED = None  # bucket key for items nobody claimed (and their share of the extras)
ROW_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240)]


def _round_shares(exact, total, ups):
    """Round exact (Fraction) shares that sum to integer `total` to integer units that still sum to it.
    Leftover units go to the largest remainders; ties go to whoever has been rounded up least so far
    (`ups` counts round-ups per position across calls), so remainders don't pile up on one person."""
    shares = [math.floor(x) for x in exact]
    rems = [x - s for x, s in zip(exact, shares)]
    for k in sorted(range(len(exact)), key=lambda k: (-rems[k], ups[k]))[:total - sum(shares)]:
        shares[k] += 1
        ups[k] += 1
    return shares


def _apportion(total, weights, ups):
    """Split integer `total` proportionally to `weights`, exact to the unit."""
    w_sum = sum(weights)
    return _round_shares([Fraction(total * w, w_sum) for w in weights], total, ups)


def split_bill(items, owners, people, tax=0, tip=0, discount=0):
    """Split a bill; each item is shared equally by its owners (a list of names per item).
    Tax, tip and discount follow each person's share of the items, in exact cents. If the items sum
    to zero or less they are split evenly among `people` instead. Items without owners, and their
    share of the extras, go to the unassigned bucket. Returns (rows, unassigned_owes)."""
    people = list(people)
    if len(set(people)) != len(people):
        raise ValueError("duplicate names in people")
    if len(owners) != len(items):
        raise ValueError("need one owner list per item")
    if any(o not in people for names in owners for o in names):
        raise ValueError("owner is not in the list of people")
    buckets = people + [UNASSIGNED]
    ups = [0] * len(buckets)
    exact = dict.fromkeys(buckets, Fraction(0))
    for item, names in zip(items, owners):
        for who in names or [UNASSIGNED]:
            exact[who] += Fraction(round(item["price"] * 100), len(names) or 1)
    total = int(sum(exact.values()))
    cols = dict(zip(buckets, ({"items": s} for s in _round_shares(list(exact.values()), total, ups))))
    weights = list(exact.values())  # exact shares, so rounding of the items does not tilt the extras
    if sum(weights) <= 0:
        buckets = people or [UNASSIGNED]
        weights = [1] * len(buckets)
        ups = [0] * len(buckets)
    for k, v in (("discount", discount), ("tax", tax), ("tip", tip)):
        shares = dict(zip(buckets, _apportion(round((v or 0) * 100), weights, ups)))
        for b, c in cols.items():
            c[k] = shares.get(b, 0)
    owes = {b: c["items"] - c["discount"] + c["tax"] + c["tip"] for b, c in cols.items()}
    rows = [{"person": p, **{k: v / 100 for k, v in cols[p].items()}, "owes": owes[p] / 100} for p in people]
    return rows, owes[UNASSIGNED] / 100


def _rgb(img):
    """Fresh RGB uint8 copy of a BGR or gray image."""
    return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)


def draw_quad(img, quad):
    """RGB copy of `img` with the receipt quadrilateral outlined (nothing drawn when quad is None)."""
    out = _rgb(img)
    if quad is not None:
        cv2.polylines(out, [np.round(quad).astype(np.int32)], True, (0, 200, 0), max(2, out.shape[1] // 300))
    return out


def draw_words(img, words):
    """RGB copy of `img` with OCR word boxes, one color per text row."""
    out = _rgb(img)
    for k, row in enumerate(group_rows(words)):
        for w in row:
            x, y = int(w["left"]), int(w["top"])
            cv2.rectangle(out, (x, y), (x + int(w["width"]), y + int(w["height"])), ROW_COLORS[k % len(ROW_COLORS)], 2)
    return out


def stage_summaries(info, stages, pre, engine="tesseract"):
    """One-line summary per stage (Detect, Rectify, Preprocess, OCR) for the app's step headers, from
    run_image's rectify_info and stages and the configuration's preprocessing options."""
    t, words, method = stages["times"], stages["words"], info.get("method")
    if method is None:
        detect = "skipped in this configuration"
    elif info["fallback"]:
        detect = "outline not found: whole photo used"
    elif method == "oracle":
        detect = "hand-labeled corners"
    elif method.endswith("+crop"):
        detect = "no clean outline: cropped to the likeliest area"
    else:
        detect = f"outline found ({method} mask)"
    h, w = stages["rectified"].shape[:2]
    return {"Detect": f"{detect} · {t['rectify']:.1f} s",
            "Rectify": f"warped flat to {w}×{h} px" if info.get("quad") else "unchanged",
            "Preprocess": f"{describe(pre).replace('+', ' · ')} · {t['preprocess']:.1f} s" if pre else "none",
            "OCR": f"{len(words)} words in {len(group_rows(words))} rows ({engine}) · {t['ocr']:.1f} s"}


def fit_height(img, max_h):
    """Downscale `img` so it is at most max_h pixels tall (for display; smaller images are returned as is)."""
    h = img.shape[0]
    return img if h <= max_h else cv2.resize(img, None, fx=max_h / h, fy=max_h / h, interpolation=cv2.INTER_AREA)


def items_frame(result):
    """The result's items as an editable table (name, qty, price)."""
    return pd.DataFrame(result["items"], columns=["name", "qty", "price"])


def priced_rows(df):
    """(row label, item) for each row of the edited table that has a price; a missing quantity counts as 1.
    st.data_editor keeps a row's index label when other rows are deleted or added, so per-item choices
    (who had it) keyed by the label stay with their item."""
    return [(label, {"name": "" if pd.isna(r.name) else str(r.name), "qty": 1 if pd.isna(r.qty) else int(r.qty),
                     "price": round(float(r.price), 2)})
            for label, r in zip(df.index, df.itertuples()) if not pd.isna(r.price)]


def zero_price_rows(df):
    """Labels of the edited table's rows priced exactly 0 (rows without a price yet are left alone)."""
    return [label for label, it in priced_rows(df) if it["price"] == 0]


def frame_to_result(df, fields):
    """Edited table + header fields (subtotal, discount, tax, tip, total) -> pipeline result with a fresh
    checksum. Rows without a price are dropped (see priced_rows)."""
    res = {"items": [it for _, it in priced_rows(df)],
           **{k: None if v is None or math.isnan(v) else v for k, v in fields.items()}}
    return {**res, "checksum": checksum(res)}


def owner_grid(rows, people, owners):
    """Who-had-what grid for st.data_editor: one row per priced item (rows from priced_rows, indexed by row
    label) with its name and price, and a checkbox column per person, ticked from owners ({label: names})."""
    return pd.DataFrame([{"_item": it["name"], "_price": it["price"], **{p: p in owners.get(label, ()) for p in people}}
                         for label, it in rows], index=[label for label, _ in rows], columns=["_item", "_price", *people])


def grid_owners(grid, people):
    """{row label: ticked names} from an edited owner_grid."""
    return {label: [p for p in people if r[p] is True or r[p] == 1] for label, r in grid.iterrows()}


def split_receipt(result, owners, people, tip_pct=0):
    """Split an (edited) result; owners has one name list per result item. A receipt without a tip gets
    tip_pct percent of its subtotal (the items sum if there is none). Returns rows and unassigned (as
    split_bill), the tip used, together (everyone plus unassigned), expected (receipt total plus the added
    tip; None without a total) and ok (together is within the checksum tolerance of expected)."""
    tip = result["tip"]
    if tip is None:
        sub = result["subtotal"] if result["subtotal"] is not None else sum(i["price"] for i in result["items"])
        tip = round(sub * tip_pct / 100, 2)
    rows, unassigned = split_bill(result["items"], owners, people, tax=result["tax"], tip=tip,
                                  discount=result["discount"])
    together = round(sum(r["owes"] for r in rows) + unassigned, 2)
    expected = None if result["total"] is None else round(result["total"] + (tip if result["tip"] is None else 0), 2)
    ok = expected is not None and abs(together - expected) <= CHECKSUM_TOL * abs(result["total"])
    return {"rows": rows, "unassigned": unassigned, "tip": tip, "together": together, "expected": expected, "ok": ok}


@lru_cache(maxsize=1)
def dataset_receipts():
    """Evaluation receipts, SRD test (hand-labeled) first, then CORD test. Cached: do not mutate the list."""
    _, test = srd_split(load_srd())
    ids = {r["id"] for r in test} & set(load_srd_labels())
    return sorted(dataset_records(ids), key=lambda r: r["dataset"] != "srd")


@lru_cache(maxsize=1)
def _cord_gt():
    return {r["id"]: r["gt"] for r in load_cord("test")}


def references(dataset, rid):
    """Reference results for one receipt: the hand/ground-truth label and the VLM prediction (None if absent)."""
    label = _cord_gt()[rid] if dataset == "cord" else load_srd_labels([rid])[rid]
    path = RESULTS / "predictions" / "VLM gemini-3.5-flash" / dataset / f"{rid}.json"
    return {"label": label, "vlm": json.loads(path.read_text()) if path.exists() else None}
