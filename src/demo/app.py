"""SplitSnap demo: photograph a receipt, watch each pipeline stage, fix the items and split the bill.

    streamlit run src/demo/app.py

Pick an evaluation receipt (SRD hand-labeled test split, CORD test) or upload / take a photo. Every
stage of the classic pipeline is shown in its own tab; the items and amounts are editable, and the
checksum and the split follow the edited values. EasyOCR configurations appear only if it is installed.
"""
import hashlib
import importlib.util
import io
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
from data import load_image  # noqa: E402

if importlib.util.find_spec("easyocr"):
    os.environ.setdefault("SPLITSNAP_EASYOCR", "1")  # pipeline.easyocr_configs is opt-in via this variable
from pipeline import get_configs, run_image  # noqa: E402

FIELDS = ["subtotal", "discount", "tax", "tip", "total"]
MIN_SIDE, MAX_SIDE = 50, 3000  # uploads: reject tiny images, downscale huge ones
VIEW_H = 650  # display height cap so a tall receipt fits on screen (the image's fullscreen button zooms in)


class TooSmall(ValueError):
    """An upload decode() rejects for having a side under MIN_SIDE px."""
CONFIG_LABELS = {  # short enough for the sidebar
    "+rectify+preprocess+layout": "Tesseract · best",
    "B0": "B0 · raw + regex",
    "+rectify": "Rectify + regex",
    "+rectify+preprocess": "Rectify + prep + regex",
    "preprocess+layout (no rectify)": "Prep + layout, no rectify",
    "oracle-rectify": "Oracle · rectify + regex",
    "oracle-rectify+preprocess+layout": "Oracle · best",
}
CHECKSUM = {"pass": ("green", ":material/check_circle:", "the items, subtotal, discount, tax, tip and total add up."),
            "fail": ("red", ":material/error:", "the amounts do not add up: review the items and fields."),
            "unchecked": ("orange", ":material/help:", "no total, or nothing to check it against: review it.")}

st.set_page_config(page_title="SplitSnap demo", page_icon="🧾", layout="wide")
ss = st.session_state


@st.cache_data
def receipts():
    return {f"{r['dataset'].upper()} {r['id']}": r for r in core.dataset_receipts()}


def decode(src):
    """Dataset path or uploaded bytes -> EXIF-corrected BGR image (like data.load_image), and the original
    size if an upload was downscaled."""
    if isinstance(src, str):
        return load_image(src), None
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(src))).convert("RGB")
    if min(im.size) < MIN_SIDE:
        raise TooSmall(f"the image is too small (under {MIN_SIDE} px on a side)")
    img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    if max(im.size) <= MAX_SIDE:
        return img, None
    f = MAX_SIDE / max(im.size)
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), im.size


@st.cache_data(show_spinner=False, max_entries=8)
def run(src, config, currency, quad):
    img, full_size = decode(src)
    return *run_image(img, get_configs()[config], currency, None if quad is None else np.array(quad)), full_size


def show(img, caption=None, channels="BGR"):
    """Show an image at most VIEW_H px tall, never wider than its column."""
    img = core.fit_height(img, VIEW_H)
    st.image(img, caption=caption, channels=channels if img.ndim == 3 else "RGB", width=img.shape[1])


def money(v, cur):
    return "—" if v is None else f"{v:,.{0 if cur == 'IDR' else 2}f} {cur}"


# ------------------------------------------------------------------ sidebar: input and configuration
with st.sidebar:
    st.title("🧾 SplitSnap")
    st.caption("A classic computer-vision pipeline: find the receipt in the photo, flatten it, clean it up, "
               "read it with OCR, parse items and totals, check the arithmetic, then split the bill.")
    source = st.radio("Source", ["Dataset receipt", "Upload photo", "Camera"], key="source")
    rec = None
    if source == "Dataset receipt":
        rec = receipts()[st.selectbox("Receipt", list(receipts()), key="receipt")]
        src, currency, quad = rec["path"], rec["currency"], rec["quad"]
    else:
        f = (st.file_uploader("Receipt photo", type=["jpg", "jpeg", "png"], key="upload") if source == "Upload photo"
             else st.camera_input("Take a photo", key="camera"))
        currency = st.radio("Currency", ["USD", "IDR"], key="currency", horizontal=True)
        src, quad = (f.getvalue() if f else None), None
    configs = [c for c in get_configs() if quad is not None or not c.startswith("oracle")]
    configs.insert(0, configs.pop(configs.index("+rectify+preprocess+layout")))
    if ss.get("config") not in configs:
        ss.pop("config", None)
    config = st.selectbox("Pipeline configuration", configs, key="config",
                          format_func=lambda c: CONFIG_LABELS.get(c, c.replace(":", " ·")))

if src is None:
    st.info("Upload a receipt photo or take one with the camera (sidebar) to start.")
    st.stop()

try:
    with st.spinner("Running the pipeline…"):
        result, stages, full_size = run(src, config, currency, quad)
except OSError:  # PIL raises UnidentifiedImageError (an OSError) for files it cannot decode
    st.error("Could not read this file as an image. Try a JPG or PNG photo.")
    st.stop()
except TooSmall as e:
    st.error(f"Could not read this file: {e}. Try a regular photo of the receipt.")
    st.stop()
except cv2.error:
    st.error("The pipeline could not process this image. Try another photo or configuration.")
    st.stop()

# A new image or configuration reseeds every editable widget from the pipeline result.
run_key = (hashlib.md5(src if isinstance(src, bytes) else src.encode()).hexdigest(), config, currency)
if ss.get("run_key") != run_key:
    ss.run_key = run_key
    for k in FIELDS:  # clamped to the inputs' range so an odd OCR value cannot break the widget
        ss[k] = None if result.get(k) is None else min(max(result[k], 0.0), 1e9)
    for k in [k for k in ss if k in ("items", "tip_pct", "owners") or str(k).startswith("grid_")]:
        del ss[k]

top = st.container()
if full_size:
    st.caption(f"The {full_size[0]}×{full_size[1]} px photo was downscaled to {MAX_SIDE} px on its long side.")
if not stages["text"].strip():
    st.info("No text was read from this image: see the OCR tab, or try a sharper, closer photo.")
names = ["Detect", "Rectify", "Preprocess", "OCR", "Items & checksum", "Split the bill"] + (["Compare"] if rec else [])
tabs = dict(zip(names, st.tabs(names)))
info = result["rectify_info"]

with tabs["Detect"]:
    quad_found = np.array(info["quad"]) if info.get("quad") else None
    show(core.draw_quad(stages["original"], quad_found), channels="RGB")
    if "method" not in info:
        st.caption("This configuration skips rectification: the photo goes to OCR as it is.")
    elif info["fallback"]:
        st.caption("The receipt outline was not found, so the whole photo is used.")
    elif info["method"].endswith("+crop"):
        st.caption("No clean receipt outline was found, so the photo is cropped to the likeliest area (green).")
    else:
        st.caption(f"Receipt outline in green ({'hand-labeled corners' if info['method'] == 'oracle' else 'detected'})"
                   ": the photo is warped so the receipt is flat and upright.")

with tabs["Rectify"]:
    show(stages["rectified"], "Perspective-corrected receipt" if info.get("quad") else "Unchanged (no warp)")

with tabs["Preprocess"]:
    show(stages["preprocessed"], f"Preprocessing: {get_configs()[config]['pre'] or 'none'}")

with tabs["OCR"]:
    show(core.draw_words(stages["preprocessed"], stages["words"]), "OCR word boxes, one color per text row", "RGB")
    with st.expander("Raw OCR text"):
        st.code(stages["text"] or "(no text)", language=None)

with tabs["Items & checksum"]:
    st.caption("Fix anything the OCR got wrong: the checksum and the split use these values.")
    photo, left, right = st.columns([2, 3, 2])
    fmt, step = ("%.0f", 1.0) if currency == "IDR" else ("%.2f", 0.01)
    with photo:  # the receipt next to the table, to check what the OCR misread
        show(stages["rectified"])
    with left:
        items = st.data_editor(
            core.items_frame(result).astype({"qty": float, "price": float}), key="items", num_rows="dynamic",
            column_config={
                "name": st.column_config.TextColumn("Item"),
                "qty": st.column_config.NumberColumn("Qty", min_value=0, step=1, format="%d"),
                "price": st.column_config.NumberColumn(f"Price ({currency})", format=fmt)})
    with right:
        fields = {k: st.number_input(k.capitalize(), min_value=0.0, max_value=1e9, value=None, step=step, format=fmt,
                                     key=k) for k in FIELDS}
edited = core.frame_to_result(items, fields)
state = edited["checksum"]

with top:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 3], gap="small")
    c1.metric("Total", money(edited["total"], currency))
    c2.metric("Items", len(edited["items"]))
    c3.metric("Runtime", f"{result['runtime_s']:.1f} s")
    with c4:
        color, icon, meaning = CHECKSUM[state]
        st.badge(state.upper(), icon=icon, color=color)
        st.caption(f"Checksum: {state} — {meaning}")

with tabs["Split the bill"]:
    people = list(dict.fromkeys(p.strip() for p in st.text_input(
        "People (comma-separated)", key="people", placeholder="e.g. Ana, Ben, Chloe").split(",") if p.strip()))
    if not people:
        st.info("Enter who was at the table, then pick who had each item.")
    elif not edited["items"]:
        st.info("No items with a price: add them in the Items & checksum tab.")
    else:
        rows = core.priced_rows(items)  # row labels survive row deletions in the items table
        ss.setdefault("owners", {})
        st.caption("Tick who had each item; tick several people to share an item evenly.")
        # A new people list or item set gets a fresh grid (the editor stores edits by row position).
        key = "grid_" + hashlib.md5(repr((people, [str(r) for r, _ in rows])).encode()).hexdigest()
        grid = st.data_editor(core.owner_grid(rows, people, ss.owners), key=key, disabled=["_item", "_price"],
                              hide_index=True, column_config={
                                  "_item": st.column_config.TextColumn("Item"),
                                  "_price": st.column_config.NumberColumn(f"Price ({currency})", format=fmt),
                                  **{p: st.column_config.CheckboxColumn(p) for p in people}})
        ss.owners.update(core.grid_owners(grid, people))
        owners = [ss.owners.get(label, []) for label, _ in rows]
        pct = 0
        if edited["tip"] is None:
            pct = st.number_input("Tip (% of subtotal)", min_value=0, max_value=100, value=0, step=1, key="tip_pct")
        s = core.split_receipt(edited, owners, people, pct)
        st.dataframe(pd.DataFrame(s["rows"]), hide_index=True)
        if any(not o for o in owners):
            st.warning(f"Some items are unassigned: {money(s['unassigned'], currency)} is not covered by anyone.")
        together, expected = s["together"], s["expected"]
        note = f"receipt total {money(edited['total'], currency)}"
        if expected is not None and edited["tip"] is None and s["tip"]:  # the tip added here is not on the receipt
            note += f" + your tip {money(s['tip'], currency)}"
        if expected is not None and round(together - expected, 2) != 0:
            note += (f", difference {money(together - expected, currency)} — "
                     + ("within the checksum tolerance" if s["ok"] else "check the fields"))
        st.markdown(f"**Everyone together: {money(together, currency)}** ({note})")

if rec:
    with tabs["Compare"]:
        refs = core.references(rec["dataset"], rec["id"])
        cols = {"Pipeline": result, "Hand label" if rec["dataset"] == "srd" else "CORD ground truth": refs["label"],
                "Gemini": refs["vlm"]}
        cols = {k: v for k, v in cols.items() if v is not None}
        st.caption("The pipeline's unedited output next to the reference label and a cached Gemini 3.5 Flash "
                   "answer (no API call is made here).")
        st.dataframe(pd.DataFrame({k: [money(v.get(f), currency) for f in FIELDS] for k, v in cols.items()},
                                  index=FIELDS))
        for col, (k, v) in zip(st.columns(len(cols)), cols.items()):
            col.markdown(f"**{k}**")
            col.dataframe(core.items_frame(v), hide_index=True)
