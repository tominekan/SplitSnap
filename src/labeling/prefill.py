"""Draft labels for every SRD receipt, parsed from its manual transcription.

    python src/labeling/prefill.py

Writes labels/srd_prefill/NNNN.json. The app opens a receipt with this draft until a label is saved,
so labeling becomes checking. Drafts never overwrite saved labels (those live in labels/srd/).
The draft uses the regex baseline parser on the transcription (clean text, so it gets most lines right)
and the rule-based SRD total (DECISIONS.md D07). An order-level discount printed between the subtotal and
the total is pre-filled too (GUIDE rule 6b). It is a starting point only: it skips item discounts and
comps (rule 3), and its tip may pick up suggested-tip lines, which the guide says to ignore.
"""
import json
import re

from labels_io import PREFILL_DIR, blank_label, receipts  # also puts src/ on the import path
from data import srd_total_from_text  # noqa: E402
from parse_regex import parse_regex  # noqa: E402

SUGGESTED_TIP = re.compile(r"suggest|tip\s*guide|\d{1,2}\s*%\s*(tip|=)", re.I)
SUBTOTAL = re.compile(r"sub\s*-?\s*total", re.I)
TOTAL = re.compile(r"(?<!sub)(?<!sub )(?<!sub-)total|amount due|balance due", re.I)
DISCOUNT = re.compile(r"discount|coupon|promo|happy\s*hour|%\s*off", re.I)
AMOUNT = re.compile(r"\(?-?\$?\s*(\d+[.,]\d{2})\)?\s*$")


def order_discount(text):
    """Sum of discount lines after the first subtotal and before the next total line, as a positive
    number (GUIDE rule 6b); None if there is none or it is 0.00."""
    total, after_sub = 0.0, False
    for line in text.splitlines():
        if SUBTOTAL.search(line):
            after_sub = True
        elif after_sub and TOTAL.search(line):
            break
        elif after_sub and DISCOUNT.search(line) and (m := AMOUNT.search(line.strip())):
            total += float(m.group(1).replace(",", "."))
    return round(total, 2) or None


def draft(rec):
    label = blank_label(rec["id"])
    if not rec["text"]:
        return label  # 5 images have no transcription: start blank
    parsed = parse_regex(rec["text"], "USD")
    for it in parsed["items"]:  # the parser trims a closing bracket: 'Bak Choy (L' -> 'Bak Choy (L)'
        if it["name"].count("(") > it["name"].count(")"):
            it["name"] += ")"
    label.update({
        "items": parsed["items"],
        "subtotal": parsed["subtotal"],
        "discount": order_discount(rec["text"]),
        "tax": parsed["tax"],
        # suggested-tip tables are not a tip (GUIDE rule 9); leave the tip for the labeler then
        "tip": None if SUGGESTED_TIP.search(rec["text"]) else parsed["tip"],
        "total": srd_total_from_text(rec["text"]) or parsed["total"],
        "prefill_source": "transcription",
    })
    return label


def main():
    PREFILL_DIR.mkdir(parents=True, exist_ok=True)
    recs = receipts()
    n_items = 0
    for rec in recs:
        label = draft(rec)
        n_items += len(label["items"])
        (PREFILL_DIR / f"{rec['id']}.json").write_text(json.dumps(label, indent=1, ensure_ascii=False) + "\n")
    with_text = sum(bool(r["text"]) for r in recs)
    print(f"Wrote {len(recs)} drafts to {PREFILL_DIR} ({with_text} from a transcription, "
          f"{len(recs) - with_text} blank), {n_items} draft items in total.")


if __name__ == "__main__":
    main()
