"""Tests for iterations 9-11: discount parsing, the digits-only re-read, rectification v2 (D25-D27)."""
import cv2
import numpy as np
import pytest

import pipeline
from ocr import reread_digits, run_tesseract
from parse_layout import apply_digit_reads, is_discount, parse_layout
from rectify import find_receipt, order_corners, quad_iou


def words_from(lines, conf=90.0):
    """Word boxes for text lines, one row per line, tokens left to right."""
    out = []
    for k, line in enumerate(lines):
        x = 10
        for t in line.split():
            out.append({"text": t, "conf": conf, "left": x, "top": 40 * k, "width": 12 * len(t), "height": 20})
            x += 12 * len(t) + 15
    return out


US_RECEIPT = ["BURGER 12.50", "Discount: BURGER -2.50", "FRIES 4.75", "SUBTOTAL 14.75",
              "Coupon (5.00)", "TAX 0.78", "TOTAL 10.53"]


# ---------------------------------------------------------------- iteration 9: discounts

@pytest.mark.parametrize("text, want", [
    ("Discount 11.00", True), ("Total Discount -5.00", True), ("Coupon (5.00)", True),
    ("Comp Item ($12.00)", True), ("Disc0unt 3.00", True), ("DISKON 5.000", True),
    ("Total after discount 45.00", False), ("TOTAL 10.53", False), ("Discover 23.10", False),
    ("Company Salad 9.00", False),
])
def test_is_discount(text, want):
    assert is_discount(text) is want


def test_discounts_item_and_order_level_usd():
    r = parse_layout(words_from(US_RECEIPT), "USD", discounts=True)
    assert [(i["name"], i["price"]) for i in r["items"]] == [("BURGER", 12.5), ("Discount: BURGER", -2.5),
                                                           ("FRIES", 4.75)]
    assert r["subtotal"] == 14.75 and r["discount"] == 5.0 and r["total"] == 10.53
    assert pipeline.checksum(r) == "pass"


def test_discounts_off_keeps_old_behavior():
    r = parse_layout(words_from(US_RECEIPT), "USD")
    assert "discount" not in r
    assert [i["price"] for i in r["items"]] == [12.5, 4.75, 5.0]  # the coupon became an item
    assert pipeline.checksum(r) == "fail"


def test_discount_total_row_is_not_the_total():
    lines = ["NASI GORENG 50.000", "SUBTOTAL 50.000", "TOTAL DISCOUNT 5.000", "TOTAL 45.000"]
    assert parse_layout(words_from(lines), "IDR")["total"] == 5000  # the old misreading
    r = parse_layout(words_from(lines), "IDR", discounts=True)
    assert r["total"] == 45000 and r["discount"] == 5000 and pipeline.checksum(r) == "pass"


def test_discount_zero_and_idr_item_discount_go_to_field():
    lines = ["NASI 30.000", "Diskon 3.000", "TEH 10.000", "Discount 0.00", "TOTAL 37.000"]
    r = parse_layout(words_from(lines), "IDR", discounts=True)
    assert [i["price"] for i in r["items"]] == [30000, 10000]
    assert r["discount"] == 3000


# ---------------------------------------------------------------- iteration 10: digit re-reads

def test_apply_digit_reads_policies():
    ws = [{"text": "S12.5O", "conf": 40, "digits": "$12.50"},     # not a price -> swapped
          {"text": "18.63", "conf": 40, "digits": "16.63"},      # a price -> kept unless low confidence counts
          {"text": "11/27/26", "conf": 20, "digits": "112726"},  # date -> never
          {"text": "4.75", "conf": 95}]                          # no re-read
    for w in ws:
        w.update(left=0, top=0, width=10, height=10)
    texts = lambda conf: [w["text"] for w in apply_digit_reads(ws, "USD", conf)]
    assert texts(None) == ["$12.50", "18.63", "11/27/26", "4.75"]
    assert texts(50) == ["$12.50", "16.63", "11/27/26", "4.75"]
    assert texts(30) == ["$12.50", "18.63", "11/27/26", "4.75"]
    assert ws[0]["text"] == "S12.5O"  # input words are not modified


def test_parse_layout_uses_digit_reads():
    ws = words_from(["FRIES 4.7S", "TOTAL 4.75"])
    ws[1]["digits"] = "4.75"
    assert parse_layout(ws, "USD")["items"] == []
    assert parse_layout(ws, "USD", digit_reads=True)["items"] == [{"name": "FRIES", "qty": 1, "price": 4.75}]


def test_reread_digits_reads_rendered_prices():
    img = np.full((160, 700), 255, np.uint8)
    cv2.putText(img, "BURGER 12.50", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3, cv2.LINE_AA)
    cv2.putText(img, "TOTAL 108.63", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 0, 3, cv2.LINE_AA)
    _, words = run_tesseract(img, psm=6)
    reread_digits(img, words)
    reads = {w.get("digits") for w in words}
    assert {"12.50", "108.63"} <= reads
    assert all("digits" not in w for w in words if w["text"].isalpha())


# ---------------------------------------------------------------- iteration 11: rectification v2

def photo(quad, size=(1200, 900)):
    """Wood-colored background with a white receipt (lines of dark 'text') filling `quad` (TL, TR, BR, BL)."""
    h, w = size
    img = np.full((h, w, 3), (40, 70, 110), np.uint8)
    src = np.float32([[0, 0], [400, 0], [400, 1000], [0, 1000]])
    paper = np.full((1000, 400, 3), 245, np.uint8)
    for y in range(60, 1000, 50):
        cv2.line(paper, (40, y), (360, y), (30, 30, 30), 6)
    M = cv2.getPerspectiveTransform(src, np.float32(quad))
    warped = cv2.warpPerspective(paper, M, (w, h), borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((1000, 400), 255, np.uint8), M, (w, h)) > 0
    img[mask] = warped[mask]
    return img


def test_v2_finds_a_tilted_receipt_and_warps_it():
    quad = np.float32([[240, 150], [670, 190], [690, 1080], [200, 1050]])  # perspective, corners 83-97 deg
    img = photo(quad)
    q, method = find_receipt(img, "v2@75")
    assert not method.endswith("+crop") and method != "fallback"
    assert quad_iou(q, order_corners(quad)) > 0.8
    assert find_receipt(img, "v2@88")[1].endswith("+crop")  # a stricter check crops the same photo


def test_v2_receipt_running_off_the_frame():
    quad = np.float32([[300, 400], [650, 380], [690, 1500], [280, 1520]])  # bottom is below the image
    img = photo(quad)
    q, method = find_receipt(img, "v2@70")
    assert method != "fallback"
    visible = np.float32([[300, 400], [650, 380], [675, 1199], [287, 1199]])
    assert quad_iou(np.clip(q, 0, [899, 1199]), visible) > 0.75


def test_v1_is_unchanged_by_default():
    img = photo(np.float32([[260, 150], [640, 190], [690, 1080], [200, 1050]]))
    assert find_receipt(img)[1] == find_receipt(img, "ours")[1]


# ---------------------------------------------------------------- wiring

def test_new_configs_and_cache_keys():
    cfgs = pipeline.get_configs()
    it11 = cfgs["rectify v2+preprocess+layout+discounts+digits"]
    assert it11["rectify"].startswith("v2") and it11["discounts"] and it11["digits"]
    assert "digits" not in cfgs["+rectify+preprocess+layout"] and "discounts" not in cfgs["+rectify+preprocess+layout"]
