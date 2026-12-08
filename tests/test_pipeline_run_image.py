"""Tests for the in-memory pipeline API: ocr_image, parse_ocr, run_image."""
import json

import cv2
import numpy as np
import pytest

import pipeline
from common import ROOT
from data import load_image

SRD_IMG = ROOT / "data" / "srd" / "1100-receipt.jpg"
# The batch pipeline's prediction for this receipt, frozen from a macOS run (Tesseract 5.5.3, conda-forge osx-arm64).
# Other builds of the same version read a few words differently (results/ is now from a Linux run), so this test
# needs a reference from the build it runs on.
SRD_SAVED = ROOT / "tests" / "fixtures" / "srd_1100_rectify_preprocess_layout_macos.json"
B0 = dict(rectify="none", pre=None, psm=3, parser="regex")
STAGE_KEYS = {"original", "rectified", "preprocessed", "words", "text", "times"}


@pytest.fixture(scope="module")
def receipt():
    """Synthetic photo: dark background, upright white receipt, black text Tesseract reads cleanly."""
    img = np.full((1200, 900, 3), 70, np.uint8)
    cv2.rectangle(img, (200, 100), (700, 1100), (255, 255, 255), -1)
    lines = ["BURGER 12.50", "FRIES 4.75", "SUBTOTAL 17.25", "TAX 1.38", "TOTAL 18.63"]
    for i, line in enumerate(lines):
        cv2.putText(img, line, (240, 250 + i * 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def test_run_image_b0_regex(receipt):
    res, stages = pipeline.run_image(receipt, B0)
    assert res["total"] == 18.63
    assert len(res["items"]) >= 2
    assert res["checksum"] == "pass"
    assert isinstance(res["runtime_s"], float) and res["runtime_s"] > 0
    assert res["rectify_info"] == {"fallback": None, "quad": None}
    assert set(stages) == STAGE_KEYS
    assert stages["original"] is receipt
    assert set(stages["times"]) == {"rectify", "preprocess", "ocr", "parse"}
    assert sum(stages["times"].values()) == pytest.approx(res["runtime_s"])
    assert np.array_equal(stages["rectified"], receipt)


def test_rectify_ours_crops_synthetic_receipt(receipt):
    res, stages = pipeline.run_image(receipt, dict(B0, rectify="ours"))
    assert res["rectify_info"]["fallback"] is False
    assert stages["rectified"].shape[0] * stages["rectified"].shape[1] < receipt.shape[0] * receipt.shape[1]
    assert res["total"] == 18.63


def test_preprocess_stage_identity_and_grayscale(receipt):
    _, s_none = pipeline.run_image(receipt, B0)
    assert s_none["preprocessed"] is s_none["rectified"]
    pre, psm = pipeline.best_preprocess()
    if pre is None:
        pytest.skip("results/preprocess_best.json missing")
    _, s_pre = pipeline.run_image(receipt, dict(B0, rectify="ours", pre=pre, psm=psm))
    assert s_pre["preprocessed"].ndim == 2


def test_layout_parser(receipt):
    res, _ = pipeline.run_image(receipt, dict(B0, parser="layout"))
    assert res["total"] == 18.63
    assert res["checksum"] == "pass"


def test_blank_image_does_not_crash():
    blank = np.full((600, 400, 3), 255, np.uint8)
    res, stages = pipeline.run_image(blank, dict(B0, rectify="ours"))
    assert res["total"] is None
    assert res["checksum"] == "unchecked"
    assert set(stages) == STAGE_KEYS


def test_ocr_image_keys_and_images(receipt):
    o = pipeline.ocr_image(receipt)
    assert set(o) - {"images"} == {"text", "words", "rectify_info", "shape", "t_rectify", "t_pre", "t_ocr"}
    assert set(o["images"]) == {"rectified", "preprocessed"}
    assert o["shape"] == list(o["images"]["preprocessed"].shape[:2])
    assert "18.63" in o["text"]
    json.dumps({k: v for k, v in o.items() if k != "images"})  # cache-serializable


def test_parse_ocr_adds_checksum(receipt):
    o = pipeline.ocr_image(receipt)
    res = pipeline.parse_ocr(o, "USD", dict(B0))
    assert res["total"] == 18.63
    assert res["checksum"] == "pass"


@pytest.mark.skipif(not (SRD_IMG.exists() and SRD_SAVED.exists()), reason="SRD receipt 1100 or saved prediction missing")
def test_srd_1100_matches_saved_prediction():
    cfg = pipeline.get_configs()["+rectify+preprocess+layout"]
    res, _ = pipeline.run_image(load_image(SRD_IMG), cfg)
    saved = json.loads(SRD_SAVED.read_text())
    for k in ["items", "subtotal", "tax", "tip", "total", "checksum"]:
        assert res[k] == saved[k], k
