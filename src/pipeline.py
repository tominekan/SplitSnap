"""The SplitSnap pipeline with switchable stages:

    image -> [rectify] -> [preprocess] -> OCR (Tesseract | EasyOCR) -> parse (regex | layout) -> checksum -> JSON

    python src/pipeline.py --config B0     # run one configuration on CORD test + all SRD, save JSONs

run_image() runs the whole sequence on a single in-memory image (e.g. the demo app).

OCR outputs are cached in data/cache/ocr/ keyed by (image, rectify mode, preprocessing, psm), so configs
that share an OCR stage (e.g. regex vs layout parsing) reuse it. Timings are stored with the cache entry.
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor

from common import CACHE, RESULTS
from data import load_cord, load_image, load_srd
from ocr import run_tesseract
from parse_layout import parse_layout
from parse_regex import parse_regex

BEST_PRE_FILE = RESULTS / "preprocess_best.json"


def best_preprocess():
    """Preprocessing + psm chosen on the SRD validation split by src/preprocess.py."""
    if BEST_PRE_FILE.exists():
        b = json.loads(BEST_PRE_FILE.read_text())
        return b["options"], b["psm"]
    return None, 3


def get_configs():
    pre, psm = best_preprocess()
    return {
        "B0": dict(rectify="none", pre=None, psm=3, parser="regex"),
        "+rectify": dict(rectify="ours", pre=None, psm=3, parser="regex"),
        "+rectify+preprocess": dict(rectify="ours", pre=pre, psm=psm, parser="regex"),
        "+rectify+preprocess+layout": dict(rectify="ours", pre=pre, psm=psm, parser="layout"),
        "oracle-rectify": dict(rectify="oracle", pre=None, psm=3, parser="regex"),
        "oracle-rectify+preprocess+layout": dict(rectify="oracle", pre=pre, psm=psm, parser="layout"),
        # extra ablation: the final pipeline with rectification switched off
        "preprocess+layout (no rectify)": dict(rectify="none", pre=pre, psm=psm, parser="layout"),
        **easyocr_configs(pre, psm),
    }


def easyocr_configs(pre, psm):
    """The best configuration with Tesseract swapped for EasyOCR (D20). Opt-in with SPLITSNAP_EASYOCR=1.
    EasyOCR itself is only imported on an OCR cache miss; then run with --workers 1 (one model per worker).
    The first EasyOCR row is iteration 5 (parser v2); the payment-line filter (iteration 7, D22) is on
    everywhere else, so the row without it shows that step."""
    import os
    if os.environ.get("SPLITSNAP_EASYOCR") != "1":
        return {}
    easy = dict(rectify="ours", psm=psm, parser="layout", engine="easyocr")
    return {
        "EasyOCR: +rectify+preprocess+layout": {**easy, "pre": pre},
        "EasyOCR: +rectify+layout (no preprocess, no payment filter)": {**easy, "pre": None, "payment_filter": "none"},
        "EasyOCR: +rectify+layout (no preprocess)": {**easy, "pre": None},
    }


CHECKSUM_TOL = 0.005  # relative tolerance of the checksum (0.5% of the total)


def checksum(r, rel_tol=CHECKSUM_TOL):
    """Three-state checksum (D16, D23): 'pass', 'fail' or 'unchecked', within 0.5% of the total.
    Identities: items = subtotal, and subtotal - discount + tax + tip = total. A missing subtotal is
    derived from the items, so only the second identity is checked. With no total, or no subtotal and
    no items, the receipt is 'unchecked': it needs review and never passes silently."""
    if r["total"] is None:
        return "unchecked"
    items_sum = sum(i["price"] for i in r["items"]) if r["items"] else None
    sub = r["subtotal"] if r["subtotal"] is not None else items_sum
    if sub is None:
        return "unchecked"
    tol = rel_tol * abs(r["total"])
    items_ok = items_sum is None or r["subtotal"] is None or abs(items_sum - r["subtotal"]) <= tol
    total_ok = abs(sub - (r.get("discount") or 0) + (r.get("tax") or 0) + (r.get("tip") or 0) - r["total"]) <= tol
    return "pass" if items_ok and total_ok else "fail"


def ocr_image(img, rectify="none", pre=None, psm=3, engine="tesseract", oracle_quad=None):
    """rectify -> preprocess -> OCR for one in-memory image (no caching). `images` holds the intermediate arrays."""
    t0 = time.perf_counter()
    info = {"fallback": None, "quad": None}
    rectified = img
    if rectify != "none":
        from rectify import rectify_image
        rectified, info = rectify_image(img, mode=rectify, oracle_quad=oracle_quad)
    t1 = time.perf_counter()
    prepped = rectified
    if pre:
        from preprocess import preprocess
        prepped = preprocess(rectified, pre)
    t2 = time.perf_counter()
    if engine.startswith("easyocr"):
        from ocr import run_easyocr
        text, words = run_easyocr(prepped)
    else:
        text, words = run_tesseract(prepped, psm=psm)
    t3 = time.perf_counter()
    return {"text": text, "words": words, "rectify_info": info, "shape": list(prepped.shape[:2]),
            "t_rectify": t1 - t0, "t_pre": t2 - t1, "t_ocr": t3 - t2,
            "images": {"rectified": rectified, "preprocessed": prepped}}


def _ocr_stage(rec, rectify, pre, psm, engine="tesseract"):
    """ocr_image for one dataset record, cached on disk."""
    if engine == "easyocr":  # the downscale cap changes EasyOCR output, so it is part of the cache key
        from ocr import EASYOCR_MAX_SIDE
        engine = f"easyocr@{EASYOCR_MAX_SIDE}"
    parts = [rec["dataset"], rec["id"], rectify, pre, psm] + ([engine] if engine != "tesseract" else [])
    key = json.dumps(parts, sort_keys=True)
    path = CACHE / "ocr" / (hashlib.md5(key.encode()).hexdigest() + ".json")
    if path.exists():
        return json.loads(path.read_text())
    out = ocr_image(load_image(rec["path"]), rectify, pre, psm, engine, oracle_quad=rec.get("quad"))
    del out["images"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def parse_ocr(o, currency, cfg):
    """parse an OCR result (regex | layout, per cfg["parser"]) and add the checksum."""
    if cfg["parser"] == "regex":
        res = parse_regex(o["text"], currency)
    else:
        res = parse_layout(o["words"], currency, raw_text=o["text"],
                           payment_filter=cfg.get("payment_filter", "both"))
    res["checksum"] = checksum(res)
    return res


def run_image(img, cfg, currency="USD", oracle_quad=None):
    """The whole pipeline on one in-memory image: returns (result, stages), stages being the intermediate
    images, OCR words and text, and the seconds each stage took."""
    o = ocr_image(img, cfg["rectify"], cfg["pre"], cfg["psm"], cfg.get("engine", "tesseract"), oracle_quad)
    t0 = time.perf_counter()
    res = parse_ocr(o, currency, cfg)
    times = {"rectify": o["t_rectify"], "preprocess": o["t_pre"], "ocr": o["t_ocr"], "parse": time.perf_counter() - t0}
    res["runtime_s"] = sum(times.values())
    res["rectify_info"] = o["rectify_info"]
    stages = {"original": img, **o["images"], "words": o["words"], "text": o["text"], "times": times}
    return res, stages


def _run_one(args):
    rec, cfg = args
    o = _ocr_stage(rec, cfg["rectify"], cfg["pre"], cfg["psm"], cfg.get("engine", "tesseract"))
    t0 = time.perf_counter()
    res = parse_ocr(o, rec["currency"], cfg)
    res["runtime_s"] = o["t_rectify"] + o["t_pre"] + o["t_ocr"] + (time.perf_counter() - t0)
    res["rectify_info"] = o["rectify_info"]
    return rec["dataset"], rec["id"], res


def dataset_records(srd_ids=None):
    """CORD test + SRD records in a common format (currency, oracle quad)."""
    recs = [{"dataset": "cord", "id": r["id"], "path": r["path"], "currency": "IDR",
             "quad": r["roi"].tolist() if r["roi"] is not None else None} for r in load_cord("test")]
    for r in load_srd():
        if srd_ids is None or r["id"] in srd_ids:
            recs.append({"dataset": "srd", "id": r["id"], "path": r["path"], "currency": "USD",
                         "quad": r["corners"].tolist() if r["corners"] is not None else None})
    return recs


def run_config(name, cfg, recs, workers=8, save=True):
    """Run one configuration over records; returns {(dataset, id): result} and saves JSONs."""
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_run_one, [(r, cfg) for r in recs], chunksize=2))
    out = {}
    for ds, rid, res in results:
        out[(ds, rid)] = res
        if save:
            p = RESULTS / "predictions" / name / ds / f"{rid}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="B0")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = get_configs()[a.config]
    t = time.time()
    res = run_config(a.config, cfg, dataset_records(), workers=a.workers)
    print(f"{a.config}: {len(res)} receipts in {time.time() - t:.0f}s -> results/predictions/{a.config}/")
