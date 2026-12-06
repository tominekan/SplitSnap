"""Tests for src/demo/core.py (bill splitting, drawing helpers, table <-> result, dataset access)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import core
import data
import pipeline

ROOT = Path(__file__).resolve().parent.parent
VLM_DIR = ROOT / "results" / "predictions" / "VLM gemini-3.5-flash"
needs_data = pytest.mark.skipif(not ((ROOT / "data" / "srd").exists() and (ROOT / "data" / "cord").exists()),
                                reason="data/srd or data/cord missing")


def items(*prices):
    return [{"name": f"i{k}", "qty": 1, "price": p} for k, p in enumerate(prices)]


def cents(x):
    return round(x * 100)


def total_cents(rows, unassigned):
    return sum(cents(r["owes"]) for r in rows) + cents(unassigned)


# ---------------------------------------------------------------- split_bill

def test_simple_split_with_extras():
    rows, un = core.split_bill(items(10.0, 30.0), [["A"], ["B"]], ["A", "B"], tax=4.0, tip=2.0, discount=4.0)
    a, b = rows
    assert [r["person"] for r in rows] == ["A", "B"]
    assert (a["items"], a["discount"], a["tax"], a["tip"], a["owes"]) == (10.0, 1.0, 1.0, 0.5, 10.5)
    assert (b["items"], b["discount"], b["tax"], b["tip"], b["owes"]) == (30.0, 3.0, 3.0, 1.5, 31.5)
    assert un == 0


def test_cents_exact_three_way_share():
    rows, un = core.split_bill(items(10.0), [["A", "B", "C"]], ["A", "B", "C"])
    assert sorted(r["items"] for r in rows) == [3.33, 3.33, 3.34]
    assert un == 0 and total_cents(rows, un) == 1000


def test_owes_identity_and_totals_with_many_people():
    people = [f"p{k}" for k in range(7)]
    its = items(9.99, 13.37, 0.01, 21.5)
    owners = [people[:7], people[:3], people[5:], []]
    rows, un = core.split_bill(its, owners, people, tax=3.17, tip=5.55, discount=1.23)
    for r in rows:
        assert cents(r["owes"]) == cents(r["items"]) - cents(r["discount"]) + cents(r["tax"]) + cents(r["tip"])
    for col, tot in (("items", 44.87), ("tax", 3.17), ("tip", 5.55), ("discount", 1.23)):
        assert sum(cents(r[col]) for r in rows) <= cents(tot)
    assert sum(cents(r["owes"]) for r in rows) + cents(un) == 4487 - 123 + 317 + 555
    assert total_cents(rows, un) == cents(round(sum(i["price"] for i in its) - 1.23 + 3.17 + 5.55, 2))
    assert un > 0


def test_shared_items_do_not_bias_first_owner():
    rows, _ = core.split_bill(items(0.29, 0.29, 0.29), [["A", "B", "C"]] * 3, ["A", "B", "C"])
    assert [r["items"] for r in rows] == [0.29, 0.29, 0.29]
    rows, _ = core.split_bill(items(0.10, 0.10), [["A", "B", "C"]] * 2, ["A", "B", "C"])
    assert max(cents(r["items"]) for r in rows) - min(cents(r["items"]) for r in rows) <= 1


def test_extra_remainders_do_not_stack_on_first_person():
    rows, _ = core.split_bill(items(10.0), [["A", "B", "C"]], ["A", "B", "C"], tax=1.0, tip=0.01)
    assert max(cents(r["owes"]) for r in rows) - min(cents(r["owes"]) for r in rows) <= 1


def test_unassigned_gets_items_and_proportional_extras():
    rows, un = core.split_bill(items(10.0, 10.0), [["A"], []], ["A"], tax=2.0)
    assert rows[0]["owes"] == 11.0
    assert un == 11.0
    assert isinstance(un, float)


def test_all_unassigned():
    rows, un = core.split_bill(items(5.0, 5.0), [[], []], ["A", "B"], tax=1.0, tip=1.0)
    assert all(r["owes"] == 0 and r["items"] == 0 for r in rows)
    assert un == 12.0


def test_single_person_owes_everything():
    rows, un = core.split_bill(items(4.5, 5.5), [["A"], ["A"]], ["A"], tax=1.0, tip=2.0, discount=3.0)
    assert rows == [{"person": "A", "items": 10.0, "discount": 3.0, "tax": 1.0, "tip": 2.0, "owes": 10.0}]
    assert un == 0


def test_negative_item_comp_line():
    rows, un = core.split_bill(items(20.0, -5.0), [["A"], ["B"]], ["A", "B"], tax=1.5)
    a, b = rows
    assert (a["items"], b["items"]) == (20.0, -5.0)
    assert a["tax"] == 2.0 and b["tax"] == -0.5  # proportional to item share of the 15.00 sum
    assert total_cents(rows, un) == cents(16.5)


def test_zero_items_sum_splits_extras_evenly():
    rows, un = core.split_bill(items(0.0), [[]], ["A", "B", "C"], tax=1.0, tip=0.5, discount=0.5)
    assert un == 0
    assert sum(cents(r["tax"]) for r in rows) == 100
    assert sum(cents(r["tip"]) for r in rows) == 50
    assert sum(cents(r["discount"]) for r in rows) == 50
    assert max(cents(r["owes"]) for r in rows) - min(cents(r["owes"]) for r in rows) <= 1
    assert total_cents(rows, un) == 100


def test_negative_items_sum_splits_extras_evenly():
    rows, un = core.split_bill(items(-3.0), [["A"]], ["A", "B"], tax=2.0)
    assert un == 0
    assert [r["tax"] for r in rows] == [1.0, 1.0]
    assert total_cents(rows, un) == cents(-1.0)


def test_none_extras_equal_zero():
    r1 = core.split_bill(items(7.0), [["A"]], ["A"], tax=None, tip=None, discount=None)
    r2 = core.split_bill(items(7.0), [["A"]], ["A"])
    assert r1 == r2 and r1[0][0]["owes"] == 7.0


def test_person_without_items_gets_zeros_and_order_follows_people():
    rows, _ = core.split_bill(items(8.0), [["B"]], ["A", "B"], tax=1.0)
    assert [r["person"] for r in rows] == ["A", "B"]
    assert rows[0] == {"person": "A", "items": 0, "discount": 0, "tax": 0, "tip": 0, "owes": 0}


def test_errors():
    with pytest.raises(ValueError):
        core.split_bill(items(1.0, 2.0), [["A"]], ["A"])
    with pytest.raises(ValueError):
        core.split_bill(items(1.0), [["Z"]], ["A"])
    with pytest.raises(ValueError):
        core.split_bill(items(1.0), [["A"]], ("A", "A"))


def test_no_people():
    rows, un = core.split_bill(items(10.0, 5.0), [[], []], [], tax=1.0, tip=0.5, discount=2.0)
    assert rows == []
    assert un == 14.5


# ---------------------------------------------------------------- drawing

def _bgr(h=40, w=60, ch=3):
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (h, w, ch) if ch == 3 else (h, w), dtype=np.uint8)


@pytest.mark.parametrize("ch", [3, 2])
def test_draw_quad(ch):
    img = _bgr(ch=ch)
    before = img.copy()
    quad = [[5, 5], [50, 8], [48, 35], [8, 30]]
    out = core.draw_quad(img, quad)
    assert out.shape == (40, 60, 3) and out.dtype == np.uint8
    assert np.array_equal(img, before)
    plain = core.draw_quad(img, None)
    assert plain.shape == (40, 60, 3) and plain.dtype == np.uint8
    assert not np.array_equal(out, plain)
    assert np.array_equal(core.draw_quad(img, np.array(quad, dtype=np.float32)), out)


def test_draw_quad_none_is_rgb_conversion():
    img = np.zeros((10, 10, 3), np.uint8)
    img[..., 0] = 200  # blue channel in BGR
    out = core.draw_quad(img, None)
    assert (out[..., 2] == 200).all() and (out[..., 0] == 0).all()


def test_draw_words():
    img = _bgr()
    before = img.copy()
    words = [{"left": 5, "top": 5, "width": 20, "height": 10, "text": "hi"}]
    out = core.draw_words(img, words)
    assert out.shape == (40, 60, 3) and out.dtype == np.uint8
    assert np.array_equal(img, before)
    plain = core.draw_words(img, [])
    assert plain.shape == (40, 60, 3) and not np.array_equal(out, plain)
    assert np.array_equal(plain, core.draw_quad(img, None))


# ---------------------------------------------------------------- items_frame / frame_to_result

FIELDS = {"subtotal": 30.0, "discount": None, "tax": 3.0, "tip": float("nan"), "total": 33.0}


def test_items_frame_columns_and_rows():
    res = {"items": [{"name": "A", "qty": 2, "price": 10.0}, {"name": "B", "qty": 1, "price": 20.0}]}
    df = core.items_frame(res)
    assert list(df.columns) == ["name", "qty", "price"]
    assert df.to_dict("records") == res["items"]


def test_items_frame_empty():
    df = core.items_frame({"items": []})
    assert list(df.columns) == ["name", "qty", "price"] and len(df) == 0


def test_round_trip():
    res = {"items": [{"name": "A", "qty": 2, "price": 10.0}, {"name": "B", "qty": 1, "price": 20.0}]}
    out = core.frame_to_result(core.items_frame(res), FIELDS)
    assert out["items"] == res["items"]
    assert all(isinstance(i["qty"], int) for i in out["items"])


def test_frame_to_result_cleanup_and_fields():
    import pandas as pd
    df = pd.DataFrame({"name": ["A", None, "C"], "qty": [None, 3, 1], "price": [10.004, 20.0, None]})
    out = core.frame_to_result(df, FIELDS)
    assert out["items"] == [{"name": "A", "qty": 1, "price": 10.0}, {"name": "", "qty": 3, "price": 20.0}]
    assert isinstance(out["items"][0]["qty"], int)
    assert (out["subtotal"], out["tax"], out["total"]) == (30.0, 3.0, 33.0)
    assert out["discount"] is None and out["tip"] is None
    assert out["checksum"] == pipeline.checksum(out) == "pass"


@pytest.mark.parametrize("total,expected", [(50.0, "fail"), (None, "unchecked")])
def test_frame_to_result_checksum_states(total, expected):
    out = core.frame_to_result(core.items_frame({"items": items(10.0, 20.0)}), {**FIELDS, "total": total})
    assert out["checksum"] == expected == pipeline.checksum(out)


def test_frame_to_result_empty_frame():
    out = core.frame_to_result(core.items_frame({"items": []}), {**FIELDS, "subtotal": None})
    assert out["items"] == []
    assert out["checksum"] == pipeline.checksum(out) == "unchecked"


# ---------------------------------------------------------------- dataset access

@needs_data
def test_dataset_receipts():
    recs = core.dataset_receipts()
    assert recs and {"dataset", "id", "path", "currency", "quad"} <= set(recs[0])
    ds = [r["dataset"] for r in recs]
    n_srd = ds.count("srd")
    assert ds == ["srd"] * n_srd + ["cord"] * (len(ds) - n_srd) and 0 < n_srd < len(ds)
    _, test = data.srd_split(data.load_srd())
    expected = {r["id"] for r in test} & set(data.load_srd_labels())
    assert {r["id"] for r in recs if r["dataset"] == "srd"} == expected
    assert {r["id"] for r in recs if r["dataset"] == "cord"} == {r["id"] for r in data.load_cord("test")}
    for r in recs:
        assert Path(r["path"]).exists()
        assert r["currency"] == ("USD" if r["dataset"] == "srd" else "IDR")


@needs_data
def test_references_srd_has_label_and_vlm():
    rid = next(r["id"] for r in core.dataset_receipts() if r["dataset"] == "srd"
               and (VLM_DIR / "srd" / f"{r['id']}.json").exists())
    ref = core.references("srd", rid)
    assert ref["label"] == data.load_srd_labels([rid])[rid]
    assert ref["vlm"] == json.loads((VLM_DIR / "srd" / f"{rid}.json").read_text())


@needs_data
def test_references_cord_label_is_gt():
    rec = data.load_cord("test")[0]
    ref = core.references("cord", rec["id"])
    assert ref["label"] == rec["gt"]
    assert set(ref) == {"label", "vlm"}


@needs_data
def test_references_vlm_missing_is_none():
    rids = [r["id"] for r in core.dataset_receipts() if r["dataset"] == "srd"
            and not (VLM_DIR / "srd" / f"{r['id']}.json").exists()]
    if not rids:
        pytest.skip("every SRD test receipt has a VLM prediction")
    ref = core.references("srd", rids[0])
    assert ref["vlm"] is None and ref["label"]["id"] == rids[0]


# ------------------------------------------------------------------ edited table -> split

def edited_frame(rows, index):
    import pandas as pd
    return pd.DataFrame(rows, columns=["name", "qty", "price"], index=index)


def test_priced_rows_keep_labels_after_delete_and_add():
    # Row 1 deleted in the editor, rows 3 and 4 added (one still without a price): labels stay with their rows.
    df = edited_frame([["a", 1, 1.0], ["c", None, 3.004], [None, 2, 4.0], ["new", 1, None]], [0, 2, 3, 4])
    rows = core.priced_rows(df)
    assert [label for label, _ in rows] == [0, 2, 3]
    assert [it for _, it in rows] == [{"name": "a", "qty": 1, "price": 1.0}, {"name": "c", "qty": 1, "price": 3.0},
                                      {"name": "", "qty": 2, "price": 4.0}]
    assert core.frame_to_result(df, dict.fromkeys(["subtotal", "discount", "tax", "tip", "total"]))["items"] == [it for _, it in rows]


def result(prices, subtotal=None, discount=None, tax=None, tip=None, total=None):
    return {"items": items(*prices), "subtotal": subtotal, "discount": discount, "tax": tax, "tip": tip, "total": total}


def test_split_receipt_receipt_tip_ignores_pct():
    s = core.split_receipt(result([10.0, 20.0], 30.0, None, 3.0, 6.0, 39.0), [["A"], ["B"]], ["A", "B"], tip_pct=50)
    assert s["tip"] == 6.0 and s["together"] == s["expected"] == 39.0 and s["ok"]
    assert [r["owes"] for r in s["rows"]] == [13.0, 26.0] and s["unassigned"] == 0


def test_split_receipt_pct_tip_on_subtotal_or_items_sum():
    s = core.split_receipt(result([10.0, 20.0], 40.0, None, 0.0, None, 40.0), [["A"], ["A"]], ["A"], tip_pct=10)
    assert s["tip"] == 4.0  # on the printed subtotal, not the items sum
    assert s["expected"] == 44.0  # the added tip counts on top of the receipt total
    assert s["together"] == 34.0 and not s["ok"]  # items (30) don't match the printed subtotal (40)
    s = core.split_receipt(result([10.0, 20.0], None, None, None, None, 30.0), [["A"], ["A"]], ["A"], tip_pct=15)
    assert s["tip"] == 4.5 and s["together"] == s["expected"] == 34.5


def test_split_receipt_reconciliation():
    owners, people = [["A"], []], ["A"]
    no_total = core.split_receipt(result([10.0, 5.0]), owners, people)
    assert no_total["expected"] is None and not no_total["ok"] and no_total["together"] == 15.0
    assert no_total["unassigned"] == 5.0
    near = core.split_receipt(result([10.0, 5.0], total=15.05), owners, people)  # 0.33% off: within 0.5%
    assert near["ok"] and near["together"] != near["expected"]
    off = core.split_receipt(result([10.0, 5.0], total=16.0), owners, people)
    assert not off["ok"]


def test_fit_height():
    tall = np.zeros((2000, 500, 3), np.uint8)
    assert core.fit_height(tall, 650).shape == (650, 162, 3)
    gray = np.zeros((300, 400), np.uint8)
    assert core.fit_height(gray, 650) is gray  # already short enough: unchanged


def test_owner_grid_round_trip_and_changes():
    rows = [(0, {"name": "Burger", "qty": 1, "price": 12.5}), (2, {"name": "Nachos", "qty": 1, "price": 9.0})]
    grid = core.owner_grid(rows, ["Ana", "Ben"], {0: ["Ana"], 2: ["Ana", "Ben"], 1: ["Ben"]})  # row 1 was deleted
    assert list(grid.columns) == ["_item", "_price", "Ana", "Ben"] and list(grid.index) == [0, 2]
    assert core.grid_owners(grid, ["Ana", "Ben"]) == {0: ["Ana"], 2: ["Ana", "Ben"]}
    grid.loc[0, "Ben"] = True  # a tick in the editor
    assert core.grid_owners(grid, ["Ana", "Ben"])[0] == ["Ana", "Ben"]
    # A new person starts unticked; a removed person's ticks are gone.
    assert core.grid_owners(core.owner_grid(rows, ["Ben", "Chloe"], {2: ["Ana", "Ben"]}), ["Ben", "Chloe"]) == \
        {0: [], 2: ["Ben"]}
    assert core.owner_grid([], ["Ana"], {}).empty


def test_stage_summaries():
    word = {"text": "TOTAL", "left": 0, "top": 0, "width": 50, "height": 10}
    stages = {"rectified": np.zeros((2140, 812, 3), np.uint8), "words": [word, dict(word, left=60), dict(word, top=40)],
              "times": {"rectify": 0.31, "preprocess": 0.94, "ocr": 1.12, "parse": 0.01}}
    pre = {"denoise": True, "upscale": True, "clahe": False, "deskew": False, "binarize": "sauvola"}
    s = core.stage_summaries({"fallback": False, "quad": [[0, 0]] * 4, "method": "paper"}, stages, pre)
    assert s == {"Detect": "outline found (paper mask) · 0.3 s", "Rectify": "warped flat to 812×2140 px",
                 "Preprocess": "denoise · upscale · sauvola · 0.9 s", "OCR": "3 words in 2 rows (tesseract) · 1.1 s"}
    detect = {m: core.stage_summaries(info, stages, None)["Detect"] for m, info in {
        "none": {"fallback": None, "quad": None},
        "fallback": {"fallback": True, "quad": None, "method": "fallback"},
        "oracle": {"fallback": False, "quad": [[0, 0]] * 4, "method": "oracle"},
        "crop": {"fallback": False, "quad": [[0, 0]] * 4, "method": "otsu+crop"}}.items()}
    assert detect["none"].startswith("skipped") and detect["fallback"].startswith("outline not found")
    assert detect["oracle"].startswith("hand-labeled") and detect["crop"].startswith("no clean outline")
    assert core.stage_summaries({"fallback": None, "quad": None}, stages, None)["Rectify"] == "unchanged"


def test_zero_price_rows():
    df = edited_frame([["Delivery", 1, 0.0], ["Burger", 1, 12.5], ["Mod", 1, 0.004], ["new", 1, None]], [0, 2, 5, 6])
    assert core.zero_price_rows(df) == [0, 5]  # rounds to 0.00; the row still being typed (no price) stays
    assert core.zero_price_rows(edited_frame([], [])) == []
