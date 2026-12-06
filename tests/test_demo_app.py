"""UI tests for src/demo/app.py with Streamlit's AppTest harness (OCR results are cached, so the suite is fast)."""
import math
import re
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "src" / "demo" / "app.py"
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "srd").exists(), reason="data/srd missing")

DEFAULT_CONFIG = "+rectify+preprocess+layout"
TABS = ["Verification", "Splitting", "Compare"]
STEPS = ["1 Detect", "2 Rectify", "3 Preprocess", "4 OCR"]
FIELDS = ["subtotal", "discount", "tax", "tip", "total"]


def start():
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    return at


def texts(at):
    """Every markdown / text / caption string on the page."""
    return [e.value for e in list(at.markdown) + list(at.text) + list(at.caption)]


def checksum_text(at):
    found = [t for t in texts(at) if "Checksum:" in t]
    assert found, "no 'Checksum:' element"
    return found[0]


def item_prices(at):
    """Prices of the items currently offered to the editor (rows without a price skipped)."""
    df = at.data_editor(key="items").value
    return [float(p) for p in df["price"] if not math.isnan(float(p))]


def num(at, key):
    v = at.number_input(key=key).value
    return 0.0 if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def split_table(at):
    tables = [d.value for d in at.dataframe if "person" in d.value.columns]
    assert tables, "no split dataframe"
    return tables[0].set_index("person")


def compare_table(at):
    tables = [d.value for d in at.dataframe if "Pipeline" in d.value.columns]
    assert tables, "no compare dataframe"
    return tables[0]


def step_labels(at):
    """Captions under the pipeline dropdown's stage thumbnails, e.g. '**1 Detect** · outline found ...'."""
    return [c.value for c in at.caption if re.match(r"\*\*\d ", c.value)]


def owner_controls(at):
    """The per-item 'who had it' button strips on the Splitting tab, in item order."""
    return [c for c in at.segmented_control if (c.key or "").startswith("own_")]


def people_header(at):
    """Names above the 'who had it' cells (each shown once, bold)."""
    bold = [c.value.strip("*") for c in at.caption if re.fullmatch(r"\*\*[^*]+\*\*", c.value)]
    return [b for b in bold if b != "Item" and not b.startswith("Price (")]


def assign_all(at, names):
    """Select `names` for every item, as clicking the buttons would."""
    for c in owner_controls(at):
        c.set_value(list(names))
    return at.run()


def test_default_run():
    at = start()
    assert at.segmented_control(key="source").value == "Dataset receipt"
    assert at.selectbox(key="receipt").options[0].startswith("SRD")
    assert at.selectbox(key="receipt").value == at.selectbox(key="receipt").options[0]
    assert at.selectbox(key="config").value == DEFAULT_CONFIG
    assert [t.label for t in at.tabs] == TABS
    assert re.search(r"Checksum:\W*(pass|fail|unchecked)\b", checksum_text(at))


def test_editing_fields_drives_checksum():
    at = start()
    sub = round(sum(item_prices(at)), 2)
    for k, v in dict(subtotal=sub, discount=0.0, tax=1.0, tip=0.0, total=round(sub + 1.0, 2)).items():
        at.number_input(key=k).set_value(v)
    at.run()
    assert not at.exception
    assert "Checksum: pass" in checksum_text(at)

    at.number_input(key="total").set_value(round(sub + 6.0, 2)).run()
    assert not at.exception
    assert "Checksum: fail" in checksum_text(at)

    at.number_input(key="total").set_value(None).run()
    assert not at.exception
    assert "Checksum: unchecked" in checksum_text(at)


def unassigned_warnings(at):
    return [w for w in at.warning if "unassigned" in w.value.lower()]


def test_split_the_bill():
    at = start()
    at.text_input(key="people").set_value("A, B").run()
    assert not at.exception
    assert owner_controls(at) and all(len(c.options) == 2 for c in owner_controls(at))
    assert people_header(at) == ["A", "B"]
    assert not any("A" in o or "B" in o for c in owner_controls(at) for o in c.options)  # cells are blank
    assign_all(at, ["A"])
    assert not at.exception
    assert all(c.value == ["A"] for c in owner_controls(at))

    tip = num(at, "tip") if any(m.key == "tip" for m in at.number_input) else 0.0
    if any(m.key == "tip_pct" for m in at.number_input):
        assert at.number_input(key="tip_pct").value == 0
    grand = sum(item_prices(at)) - num(at, "discount") + num(at, "tax") + tip
    table = split_table(at)
    assert list(table.index) == ["A", "B"]
    assert table.loc["A", "owes"] == pytest.approx(grand, abs=0.011)
    assert table.loc["B", "owes"] == 0
    assert not unassigned_warnings(at)

    owner_controls(at)[0].set_value([]).run()
    assert not at.exception
    assert unassigned_warnings(at)


def test_config_switch_resets_fields():
    at = start()
    at.number_input(key="tax").set_value(123.45).run()
    assert num(at, "tax") == pytest.approx(123.45)
    at.selectbox(key="config").set_value("B0").run()
    assert not at.exception
    assert at.selectbox(key="config").value == "B0"
    tax = at.number_input(key="tax").value
    assert tax != 123.45
    assert "Checksum:" in checksum_text(at)


def test_upload_without_file_shows_info():
    at = start()
    at.segmented_control(key="source").set_value("Upload photo").run()
    assert not at.exception
    assert len(at.info) >= 1
    assert len(at.tabs) == 0


def test_cord_receipt():
    at = start()
    cord = [o for o in at.selectbox(key="receipt").options if o.startswith("CORD")]
    assert cord, "no CORD receipts offered"
    at.selectbox(key="receipt").set_value(cord[0]).run()
    assert not at.exception
    assert at.selectbox(key="receipt").value == cord[0]
    assert "Checksum:" in checksum_text(at)
    assert "CORD ground truth" in compare_table(at).columns


def test_compare_tab_srd():
    cols = compare_table(start()).columns
    assert "Pipeline" in cols and "Hand label" in cols


def test_upload_real_image():
    img = sorted((ROOT / "data" / "srd").glob("*.jpg"))[0]
    at = start()
    at.segmented_control(key="source").set_value("Upload photo").run()
    at.file_uploader(key="upload").set_value((img.name, img.read_bytes(), "image/jpeg")).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == [t for t in TABS if t != "Compare"]
    assert "Checksum:" in checksum_text(at)


def test_upload_undecodable():
    at = start()
    at.segmented_control(key="source").set_value("Upload photo").run()
    at.file_uploader(key="upload").set_value(("bad.jpg", b"not an image", "image/jpeg")).run()
    assert not at.exception
    assert any("Could not read this file" in e.value for e in at.error)
    assert len(at.tabs) == 0


def test_duplicate_people():
    at = start()
    at.text_input(key="people").set_value("A, A, B").run()
    assert not at.exception
    assert people_header(at) == ["A", "B"] and len(owner_controls(at)[0].options) == 2
    assert list(split_table(at).index) == ["A", "B"]


def test_upload_degenerate_image():
    """A 1x3000 px image (it used to crash receipt detection) is rejected as too small, with no traceback."""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (1, 3000), "white").save(buf, "JPEG")
    at = start()
    at.segmented_control(key="source").set_value("Upload photo").run()
    at.file_uploader(key="upload").set_value(("thin.jpg", buf.getvalue(), "image/jpeg")).run()
    assert not at.exception
    assert any("Could not read this file" in e.value for e in at.error)
    assert len(at.tabs) == 0


def test_tip_pct_total_matches_checksum():
    at = start()
    at.text_input(key="people").set_value("A, B").run()
    assign_all(at, ["A"])
    at.number_input(key="tip_pct").set_value(15).run()
    assert not at.exception
    together = [t for t in texts(at) if "Everyone together" in t]
    assert together and "check the fields" not in together[0]


def test_edits_survive_source_switch():
    at = start()
    at.number_input(key="tax").set_value(7.0).run()
    at.segmented_control(key="source").set_value("Upload photo").run()
    at.segmented_control(key="source").set_value("Dataset receipt").run()
    assert not at.exception
    assert at.number_input(key="tax").value == 7.0

    receipt = at.selectbox(key="receipt")
    first, other = receipt.options[0], receipt.options[1]
    receipt.set_value(other).run()
    at.selectbox(key="receipt").set_value(first).run()
    assert not at.exception
    assert at.number_input(key="tax").value != 7.0


def upload(at, img):
    """Upload a numpy image as a PNG."""
    import cv2
    at.segmented_control(key="source").set_value("Upload photo").run()
    at.file_uploader(key="upload").set_value(("photo.png", cv2.imencode(".png", img)[1].tobytes(),
                                                     "image/png")).run()
    assert not at.exception
    return at


def test_oracle_config_on_labeled_corners():
    at = start()
    labels = at.selectbox(key="config").options  # AppTest lists the displayed labels
    assert "Pipeline: Oracle · best" in labels, "SRD test receipts have hand-labeled corners, so oracle configs are offered"
    at.selectbox(key="config").set_value("oracle-rectify+preprocess+layout").run()
    assert not at.exception
    assert "hand-labeled corners" in step_labels(at)[0]
    upload(at, np.full((200, 200, 3), 255, np.uint8))  # uploads have no corners: back to the default config
    assert at.selectbox(key="config").value == DEFAULT_CONFIG


def test_idr_amounts_without_decimals():
    at = start()
    cord = next(o for o in at.selectbox(key="receipt").options if o.startswith("CORD"))
    at.selectbox(key="receipt").set_value(cord).run()
    assert at.number_input(key="total").proto.format == "%.0f"
    assert any(re.fullmatch(r"Rp [\d,]+", str(m.value)) for m in at.metric)  # rupiah, no cents


def test_blank_upload_says_no_text():
    at = upload(start(), np.full((300, 200, 3), 255, np.uint8))
    assert any("No text was read" in i.value for i in at.info)


def test_huge_upload_is_downscaled():
    at = upload(start(), np.full((60, 3200, 3), 255, np.uint8))
    assert any("downscaled to 3000 px" in t for t in texts(at))


def test_pipeline_steps_in_order_with_summaries():
    labels = step_labels(start())
    assert [re.sub(r"\*", "", lab).split(" · ")[0] for lab in labels] == STEPS
    assert all(re.search(r" · \S", lab) for lab in labels)  # each caption carries a summary
    assert [e.label for e in start().expander] == ["Preprocessing Pipeline"]


def test_next_buttons_walk_the_flow():
    at = start()
    assert not [b for b in at.button if b.key == "next_Verification"]  # Verification is the first tab
    at.button(key="next_Splitting").click().run()
    assert at.session_state["tab"] == "Splitting"
    assert any("Checksum:" in t for t in texts(at))  # the checksum lives on the Verification tab
    at.session_state["tab"] = "Compare"
    upload(at, np.full((200, 200, 3), 255, np.uint8))  # uploads have no Compare tab: back to the first tab
    assert "tab" not in at.session_state or at.session_state["tab"] != "Compare"


def test_remove_zero_priced_items():
    import pandas as pd
    at = start()
    at.session_state["items_base"] = pd.DataFrame({"name": ["Delivery", "Burger", "Water"], "qty": [1.0, 1.0, 1.0],
                                                   "price": [0.0, 12.5, 0.0]}, index=[0, 1, 2])
    at.run()
    assert at.button(key="drop_zero").label.endswith("(2)") and not at.button(key="drop_zero").disabled
    at.button(key="drop_zero").click().run()
    assert not at.exception
    df = at.data_editor(key="items").value
    assert list(df["name"]) == ["Burger"] and list(df.index) == [1]  # the kept row keeps its label
    assert at.button(key="drop_zero").disabled


def test_person_cards():
    at = start()
    at.text_input(key="people").set_value("A, B").run()
    assign_all(at, ["A"])
    cards = {m.label: m.value for m in at.metric if m.label in ("A", "B")}
    table = split_table(at)
    assert cards == {"A": f"${table.loc['A', 'owes']:,.2f}", "B": "$0.00"}
    assert "Nothing ticked yet" in texts(at)  # B's card


def test_chrome_css_targets_exist_in_installed_streamlit():
    """The page CSS only uses data-testid selectors; fail loudly if a Streamlit upgrade renames one."""
    import streamlit
    css = APP.read_text().split('CHROME_CSS = """<style>')[1].split('</style>"""')[0]
    assert "<" not in css and "/*" not in css, "Streamlit's sanitizer drops a style block containing tag-like text"
    ids = re.findall(r'data-testid="(\w+)"', css)
    assert ids, "no data-testid selectors found in CHROME_CSS"
    bundle = " ".join(p.read_text(errors="ignore") for p in (Path(streamlit.__file__).parent / "static").rglob("*.js"))
    assert [t for t in ids if t not in bundle] == []


def test_selections_survive_people_changes():
    at = start()
    at.text_input(key="people").set_value("A, B").run()
    assign_all(at, ["A", "B"])
    at.text_input(key="people").set_value("A, B, C").run()  # a new person keeps everyone's selections
    assert people_header(at) == ["A", "B", "C"]
    assert all(c.value == ["A", "B"] for c in owner_controls(at))
    at.text_input(key="people").set_value("B, C").run()  # a removed person's selections go with them
    assert all(c.value == ["B"] for c in owner_controls(at))
    assert not at.exception


def test_dollar_amounts_escaped_in_markdown():
    """Two unescaped $ in one markdown string render as math, so every $ in markdown text is escaped."""
    at = start()
    at.text_input(key="people").set_value("A, B").run()
    at.number_input(key="tip_pct").set_value(15).run()
    together = [t for t in texts(at) if "Everyone together" in t]
    assert together and together[0].count("$") >= 2 and together[0].count("$") == together[0].count(r"\$")
