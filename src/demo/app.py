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
VIEW_H, THUMB_H = 650, 260  # display height caps so a tall receipt fits on screen (fullscreen button zooms in)


class TooSmall(ValueError):
    """An upload decode() rejects for having a side under MIN_SIDE px."""
CONFIG_LABELS = {  # short enough for the header card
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

# Page CSS. The toolbar menu is off through config (client.toolbarMode); the first two rules hide the empty header
# bar left behind and the space reserved for it. The rest styles the Splitting table, scoped by the documented
# class Streamlit gives keyed containers (st-key- plus the key): square cells, ruled rows, a tinted header.
# Only data-testid selectors (Streamlit's own test hooks, checked against the installed version by
# tests/test_demo_app.py); if one stops matching, that bit of styling is simply lost. Keep comments and angle
# brackets out of the CSS: Streamlit's HTML sanitizer drops the whole style block if it sees something tag-like.
CHROME_CSS = """<style>
[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 2rem; }
.st-key-split_table [data-testid="stButtonGroup"] button { border-radius: 0 !important; }
.st-key-split_head { background: #f1efe9; padding: 0.35rem 0.75rem; }
.st-key-split_table [class*="st-key-split_row_"] { border-top: 1px solid #e6e2d8; padding: 0.35rem 0.75rem; }
</style>"""

st.set_page_config(page_title="SplitSnap demo", page_icon="🧾", layout="wide")
st.html(CHROME_CSS)  # style-only HTML takes no space in the page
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


def show(img, caption=None, channels="BGR", max_h=None):
    """Show an image at most max_h (default VIEW_H) px tall, never wider than its column."""
    img = core.fit_height(img, max_h or VIEW_H)
    st.image(img, caption=caption, channels=channels if img.ndim == 3 else "RGB", width=img.shape[1])


def money(v, cur):
    """$1,234.56 for USD, Rp 60,000 for IDR (no cents); minus sign in front."""
    if v is None:
        return "—"
    sign, amount = "-" if v < 0 else "", f"{abs(v):,.{0 if cur == 'IDR' else 2}f}"
    return f"{sign}Rp {amount}" if cur == "IDR" else f"{sign}${amount}"


def md(text):
    """Escape $ for markdown elements (two $ signs would otherwise render the text between them as math)."""
    return text.replace("$", r"\$")


# ------------------------------------------------------------------ header: input and configuration
st.title("SplitSnap")
with st.container(border=True):
    pick, detail, conf = st.columns([4, 3, 3], vertical_alignment="center")
    source = pick.segmented_control("Source", ["Dataset receipt", "Upload photo", "Camera"], key="source",
                                    default="Dataset receipt", required=True, label_visibility="collapsed")
    rec = None
    if source == "Dataset receipt":
        rec = receipts()[detail.selectbox("Receipt", list(receipts()), key="receipt", label_visibility="collapsed")]
        src, currency, quad = rec["path"], rec["currency"], rec["quad"]
    else:  # photos are read as US receipts (the CORD receipts in IDR are dataset-only)
        f = (st.file_uploader("Receipt photo", type=["jpg", "jpeg", "png"], key="upload") if source == "Upload photo"
             else st.camera_input("Take a photo", key="camera"))
        src, currency, quad = (f.getvalue() if f else None), "USD", None
    configs = [c for c in get_configs() if quad is not None or not c.startswith("oracle")]
    configs.insert(0, configs.pop(configs.index("+rectify+preprocess+layout")))
    if ss.get("config") not in configs:
        ss.pop("config", None)
    config = conf.selectbox("Pipeline configuration", configs, key="config", label_visibility="collapsed",
                            format_func=lambda c: "Pipeline: " + CONFIG_LABELS.get(c, c.replace(":", " ·")))

if src is None:
    st.info("Drop a receipt photo above, or take one with the camera, to start.")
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
    for k in [k for k in ss if k in ("items", "tip_pct", "owners") or str(k).startswith("own_")]:
        del ss[k]
    ss.items_base = core.items_frame(result).astype({"qty": float, "price": float})  # the editor starts from this
if ss.pop("items_reset", False):  # rows were removed by a button: restart the editor from the new items_base
    ss.pop("items", None)

if full_size:
    st.caption(f"The {full_size[0]}×{full_size[1]} px photo was downscaled to {MAX_SIDE} px on its long side.")
if not stages["text"].strip():
    st.info("No text was read from this image: see the Preprocessing Pipeline (bottom of Verification), or try a sharper, closer photo.")
names = ["Verification", "Splitting"] + (["Compare"] if rec else [])
if ss.get("tab") not in names:  # e.g. Compare after switching to an upload
    ss.pop("tab", None)
tabs = dict(zip(names, st.tabs(names, key="tab", on_change="rerun")))


def next_button(to):
    """Primary button that opens tab `to` (the flow is Verification -> Splitting)."""
    st.button(f"Next: {to} →", key=f"next_{to}", type="primary", on_click=lambda: ss.update(tab=to))


info, cfg = result["rectify_info"], get_configs()[config]
views = {  # stage -> (image, channels)
    "Detect": (core.draw_quad(stages["original"], np.array(info["quad"]) if info.get("quad") else None), "RGB"),
    "Rectify": (stages["rectified"], "BGR"),
    "Preprocess": (stages["preprocessed"], "BGR"),
    "OCR": (core.draw_words(stages["preprocessed"], stages["words"]), "RGB"),
}
summaries = core.stage_summaries(info, stages, cfg["pre"], cfg.get("engine", "tesseract"))

with tabs["Verification"]:
    top = st.container(border=True)  # checksum and totals, filled once the edited values are known
    photo, left, right = st.container(border=True).columns([2, 3, 2])
    fmt, step = ("%.0f", 1.0) if currency == "IDR" else ("%.2f", 0.01)
    with photo:  # the receipt next to the table, to check what the OCR misread
        show(stages["rectified"])
    with left:
        items = st.data_editor(
            ss.items_base, key="items", num_rows="dynamic", hide_index=True,
            column_config={
                "name": st.column_config.TextColumn("Item"),
                "qty": st.column_config.NumberColumn("Qty", min_value=0, step=1, format="%d"),
                "price": st.column_config.NumberColumn(f"Price ({currency})", format=fmt)})
        zeros = core.zero_price_rows(items)
        if st.button(f"Remove items priced 0 ({len(zeros)})", key="drop_zero", disabled=not zeros,
                     help="Delete lines such as '0.00 Delivery' or modifiers"):
            ss.items_base, ss.items_reset = items.drop(index=zeros), True  # keeps the other rows' labels (owners)
            st.rerun()
    with right:
        fields = {k: st.number_input(k.capitalize(), min_value=0.0, max_value=1e9, value=None, step=step, format=fmt,
                                     key=k) for k in FIELDS}
    next_button("Splitting")
    with st.expander("Preprocessing Pipeline"):
        strip = st.columns([4, 1, 4, 1, 4, 1, 4])
        for k, (stage, (img, channels)) in enumerate(views.items()):
            if k:  # arrow level with the middle of the thumbnails
                strip[2 * k - 1].markdown(f"<div style='text-align:center;font-size:2rem;padding-top:{THUMB_H // 2 - 28}px'>"
                                          "→</div>", unsafe_allow_html=True)
            with strip[2 * k]:
                show(img, channels=channels, max_h=THUMB_H)
                st.caption(f"**{k + 1} {stage}** · {summaries[stage]}")
edited = core.frame_to_result(items, fields)
state = edited["checksum"]

with top:
    c1, c2, c3, c4 = st.columns([2, 1, 1, 4], gap="small", vertical_alignment="center")
    c1.metric("Total", money(edited["total"], currency))
    c2.metric("Items", len(edited["items"]))
    c3.metric("Runtime", f"{result['runtime_s']:.1f} s")
    with c4:
        color, icon, meaning = CHECKSUM[state]
        st.badge(state.upper(), icon=icon, color=color)
        st.caption(f"Checksum: {state} — {meaning}")

with tabs["Splitting"]:
    people = list(dict.fromkeys(p.strip() for p in st.text_input(
        "People (comma-separated)", key="people", placeholder="e.g. Ana, Ben, Chloe", width=480).split(",")
        if p.strip()))
    if not people:
        st.info("Enter who was at the table, then pick who had each item.")
    elif not edited["items"]:
        st.info("No items with a price: add them in the Verification tab.")
    else:
        rows = core.priced_rows(items)  # row labels survive row deletions in the items table
        ss.setdefault("owners", {})  # row label -> names, kept across people-list changes
        st.caption("Click who had each item; pick several people to share an item evenly.")
        tag = hashlib.md5(repr(people).encode()).hexdigest()[:8]  # new people list: fresh buttons, seeded from owners
        layout = [3, 1, 6]
        # Cells are blank buttons (selected ones fill in). Each label is a no-break space plus a different number
        # of zero-width spaces: invisible, but distinct, which Streamlit's test harness needs to tell them apart.
        blank = {p: "\u00a0" + "\u200b" * k for k, p in enumerate(people)}
        with st.container(key="split_table", border=True, gap=None):
            head = st.container(key="split_head").columns(layout, vertical_alignment="center")
            head[0].caption("**Item**")
            head[1].caption(f"**Price ({currency})**")
            for col, p in zip(head[2].columns(len(people)), people):  # names once, above their column of cells
                col.caption(f"**{p}**", text_alignment="center")
            for label, it in rows:
                name, price, who = st.container(key=f"split_row_{label}").columns(layout, vertical_alignment="center")
                name.write(it["name"] or "Item")
                price.write(f"{it['price']:,.{0 if currency == 'IDR' else 2}f}")
                ss.owners[label] = who.segmented_control(
                    it["name"] or "Item", people, selection_mode="multi", key=f"own_{label}_{tag}", width="stretch",
                    format_func=blank.get, default=[p for p in ss.owners.get(label, []) if p in people],
                    label_visibility="collapsed")
        owners = [ss.owners[label] for label, _ in rows]
        pct = 0
        if edited["tip"] is None:
            pct = st.number_input("Tip (% of subtotal)", min_value=0, max_value=100, value=0, step=1, key="tip_pct",
                                  width=220)
        s = core.split_receipt(edited, owners, people, pct)
        if any(not o for o in owners):
            st.warning(md(f"Some items are unassigned: {money(s['unassigned'], currency)} is not covered by anyone."))
        cards = st.columns(min(len(people), 4))
        for k, r in enumerate(s["rows"]):  # one card per person: what they owe, what they had
            with cards[k % len(cards)].container(border=True):
                st.metric(r["person"], money(r["owes"], currency))
                had = [(it["name"] or "Item") + (" (shared)" if len(o) > 1 else "")
                       for it, o in zip(edited["items"], owners) if r["person"] in o]
                st.caption(", ".join(had) or "Nothing ticked yet")
                extras = [f"{f.capitalize()} {money(r[f], currency)}" for f in ("discount", "tax", "tip") if r[f]]
                if extras:
                    st.caption(md(" · ".join(extras)))
        with st.expander("Breakdown table"):
            st.dataframe(pd.DataFrame(s["rows"]), hide_index=True, column_config={
                "person": st.column_config.TextColumn("Person"),
                **{k: st.column_config.NumberColumn(k.capitalize(), format=fmt)
                   for k in ["items", "discount", "tax", "tip", "owes"]}})
        together, expected = s["together"], s["expected"]
        note = f"receipt total {money(edited['total'], currency)}"
        if expected is not None and edited["tip"] is None and s["tip"]:  # the tip added here is not on the receipt
            note += f" + your tip {money(s['tip'], currency)}"
        if expected is not None and round(together - expected, 2) != 0:
            note += (f", difference {money(together - expected, currency)} — "
                     + ("within the checksum tolerance" if s["ok"] else "check the fields"))
        st.markdown(md(f"**Everyone together: {money(together, currency)}** ({note})"))

if rec:
    with tabs["Compare"]:
        refs = core.references(rec["dataset"], rec["id"])
        cols = {"Pipeline": result, "Hand label" if rec["dataset"] == "srd" else "CORD ground truth": refs["label"],
                "Gemini": refs["vlm"]}
        cols = {k: v for k, v in cols.items() if v is not None}
        st.caption("The pipeline's unedited output next to the reference label and a cached Gemini 3.5 Flash "
                   "answer (no API call is made here).")
        st.dataframe(pd.DataFrame({k: [money(v.get(f), currency) for f in FIELDS] for k, v in cols.items()},
                                  index=[f.capitalize() for f in FIELDS]))
        item_cols = {"name": st.column_config.TextColumn("Item"), "qty": st.column_config.NumberColumn("Qty"),
                     "price": st.column_config.NumberColumn(f"Price ({currency})", format=fmt)}
        for col, (k, v) in zip(st.columns(len(cols)), cols.items()):
            col.markdown(f"**{k}**")
            col.dataframe(core.items_frame(v), hide_index=True, column_config=item_cols)
