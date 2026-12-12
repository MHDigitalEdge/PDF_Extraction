import re
from datetime import datetime
from exp import TD_bank
import pymupdf
import pandas as pd
import numpy as np
from rapidocr_onnxruntime import RapidOCR
from functools import lru_cache

CC_OCR = None
CC_OCR_DPI = 300
CC_MIN_WORDS = 5          # isse kam words ho to page scanned maana jaye

CC_WORDS_CACHE = {}      # (doc id, page number) -> (words, is_ocr)


def CC_ocr_words(page, dpi=CC_OCR_DPI):
    """Scanned page -> PyMuPDF jaisi word tuples (x0, y0, x1, y1, text)."""
    global CC_OCR
    if CC_OCR is None:
        CC_OCR = RapidOCR()

    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
    result, _ = CC_OCR(img)

    scale = 72 / dpi
    words = []
    for box, text, conf in (result or []):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1 = min(xs) * scale, max(xs) * scale
        y0, y1 = min(ys) * scale, max(ys) * scale

        tokens = str(text).split()
        if not tokens:
            continue
        total = sum(len(t) for t in tokens) + (len(tokens) - 1)
        per_char = (x1 - x0) / max(total, 1)
        cx = x0
        for t in tokens:
            w = len(t) * per_char
            words.append((cx, y0, cx + w, y1, t))
            cx += w + per_char
    return words


def CC_get_words(page):
    """Normal page: get_text('words'). Scanned page: OCR. Har page ek hi baar."""
    key = (id(page.parent), page.number)
    if key not in CC_WORDS_CACHE:
        w = page.get_text("words")
        CC_WORDS_CACHE[key] = (w, False) if len(w) >= CC_MIN_WORDS else (CC_ocr_words(page), True)
    return CC_WORDS_CACHE[key]
# ------------------------------------------------------------------
# Settings
# ------------------------------------------------------------------
CC_DATE_TOKENS   = {"date", "transactiondate", "transdate", "postingdate", "postdate"}
CC_DATE_PREFIX   = {"trans", "transaction", "post", "posting"}
CC_DESC_TOKENS   = {"activity", "description", "details"}
CC_TYPE_TOKENS   = {"type", "spend", "categories"}
CC_AMOUNT_TOKENS = {"amount"}

CC_FOOTER_MARKERS = []      # abhi khali (lowercase mein add karna)
CC_X_MARGIN = 40            # Amount header ke right edge ke baad itni jagah tak table maani jaye
CC_MAX_WRAP_GAP = 12        # wrapped line pichli line se is se zyada neeche na ho
CC_MAX_WRAP_LINES = 2       # ek transaction ke saath zyada se zyada itni wrapped lines
CC_WRAP_X_TOL = 12

CC_M = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
     r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
CC_D = (rf"(?:{CC_M}\s*\d{{1,2}}|\d{{1,2}}\s*{CC_M}"
     rf"|\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[/\-]\d{{1,2}}(?:[/\-]\d{{2,4}})?)")

CC_DATE_RE = re.compile(rf"^{CC_D}(?:,?\s*\d{{4}})?$", re.I)
CC_AMOUNT_PAT = r"\(?-?\$?-?[\d,]+\.\d{2}\)?-?(?:cr|dr)?"
CC_AMOUNT_RE = re.compile(rf"^{CC_AMOUNT_PAT}$", re.I)
CC_NUM_START = re.compile(r"^\(?\$?[\d,]+\.\d{2}")
CC_SIGN_TOKENS = {"-", "$", "-$", "$-"}

CC_DUE_DATE_PATTERN = (
    rf"(?:{CC_M}\s*\d{{1,2}}(?:st|nd|rd|th)?,?\s*\d{{4}}"
    rf"|\d{{1,2}}\s*{CC_M},?\s*\d{{4}}"
    rf"|\d{{1,2}}[/\-.]\d{{1,2}}[/\-.]\d{{2,4}}"
    rf"|\d{{4}}-\d{{2}}-\d{{2}})"
)
CC_DUE_RE = re.compile(
    rf"(?:payment\s+due\s+date|due\s+date|payment\s+due)[^\d]{{0,60}}?({CC_DUE_DATE_PATTERN})",
    re.I,
)

CC_MONTH_MAP = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# ------------------------------------------------------------------
# Amount / date helpers
# ------------------------------------------------------------------
def CC_to_number(s):
    """'-33.00', '- 33.00', '(33.00)', '33.00-', '$33.00CR' -> float (negative sign ke saath)."""
    s = str(s).lower().replace("$", "").replace(",", "").replace(" ", "")
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1]
    s = s.strip("()")
    if s.startswith("-"):
        neg, s = True, s[1:]
    if s.endswith("-"):
        neg, s = True, s[:-1]
    if s.endswith("cr"):
        neg, s = True, s[:-2]
    if s.endswith("dr"):
        s = s[:-2]
    s = s.strip("-")
    try:
        v = float(s)
    except ValueError:
        return float("nan")
    return -v if neg else v


# CHANGED (1/4): dayfirst parameter add hua. Default False = purana behavior (MM/DD).
def CC_parse_date(text, due=None, dayfirst=False):
    """Text -> datetime. Saal na ho to payment due date se lagta hai.
    dayfirst=True ho to 13/11 ya 04/12 ko DD/MM maana jayega."""
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", str(text).strip(), flags=re.I).replace(",", " ")
    t = " ".join(t.split())

    month = day = year = None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", t)
    if m:
        year, month, day = int(m[1]), int(m[2]), int(m[3])
    else:
        m = re.match(r"^([a-z]{3})[a-z]*\.?\s*(\d{1,2})(?:\s+(\d{4}))?$", t, re.I)
        if m:
            month, day, year = CC_MONTH_MAP[m[1].lower()], int(m[2]), int(m[3]) if m[3] else None
        else:
            m = re.match(r"^(\d{1,2})\s*([a-z]{3})[a-z]*\.?(?:\s+(\d{4}))?$", t, re.I)
            if m:
                month, day, year = CC_MONTH_MAP[m[2].lower()], int(m[1]), int(m[3]) if m[3] else None
            else:
                m = re.match(r"^(\d{1,2})[/\-.](\d{1,2})(?:[/\-.](\d{2,4}))?$", t)
                if m:
                    a, b = int(m[1]), int(m[2])
                    day, month = (a, b) if dayfirst else (b, a)   # pehle: month, day = a, b
                    year = int(m[3]) if m[3] else None
                    if year is not None and year < 100:
                        year += 2000
    if month is None:
        return pd.NaT
    try:
        if year is not None:
            return datetime(year, month, day)
        if due is None:
            return pd.NaT
        d = datetime(due.year, month, day)
        return d if d <= due else datetime(due.year - 1, month, day)
    except ValueError:
        return pd.NaT


# CHANGED (2/4): naya helper, sirf date order detect karta hai
def CC_detect_dayfirst(doc, raw_dates):
    """dd/mm ya mm/dd ka pata lagao. True = day pehle."""
    # 1) header mein "dd/mm" ya "mm/dd" likha ho
    for page in doc:
        t = " ".join(w[4] for w in CC_get_words(page)[0]).lower()
        if "dd/mm" in t:
            return True
        if "mm/dd" in t:
            return False
    # 2) data se: 13/11 jaisi date mili (pehla part > 12) to dayfirst
    first_big = second_big = False
    for s in raw_dates:
        m = re.match(r"^(\d{1,2})[/\-.](\d{1,2})", str(s))
        if m:
            first_big |= int(m[1]) > 12
            second_big |= int(m[2]) > 12
    return first_big and not second_big


def CC_find_payment_due_date(doc):
    texts = []
    for page in doc:
        words, _ = CC_get_words(page)
        t = " ".join(w[4] for w in sorted(words, key=lambda w: (round(w[1] / 3), w[0])))
        texts.append(t)
        m = CC_DUE_RE.search(t)
        if m:
            d = CC_parse_date(re.sub(r"\s+", " ", m.group(1)))
            if not pd.isna(d):
                return d
    m = re.search(r"\b(20\d{2})\b", texts[0] if texts else "")
    return datetime(int(m.group(1)), 12, 31) if m else None


# ------------------------------------------------------------------
# Word / line helpers
# ------------------------------------------------------------------
def CC_norm(text):
    return re.sub(r"[^a-z]", "", text.lower())


def CC_get_lines(words, tol=3):
    """Words ko y-center ke hisaab se rows mein group karo."""
    ws = sorted(words, key=lambda w: (w[1] + w[3]) / 2)
    lines = []
    for w in ws:
        yc = (w[1] + w[3]) / 2
        if lines and abs(lines[-1]["y"] - yc) <= tol:
            L = lines[-1]
            L["words"].append(w)
            L["y"] = sum((v[1] + v[3]) / 2 for v in L["words"]) / len(L["words"])
        else:
            lines.append({"y": yc, "words": [w]})
    for L in lines:
        L["words"].sort(key=lambda w: w[0])
    return lines


def CC_get_vertical_boxes(page):
    boxes = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            if abs(line["dir"][1]) > 0.5:
                boxes.append(pymupdf.Rect(line["bbox"]))
    return boxes


def CC_page_words(page, cut_y=0, x_limit=None):
    words, is_ocr = CC_get_words(page)
    boxes = [] if is_ocr else CC_get_vertical_boxes(page)
    out = []
    for w in words:
        x0, y0, x1, y1 = w[:4]
        if y0 < cut_y:
            continue
        if x_limit is not None and x0 >= x_limit:
            continue
        if boxes:
            c = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
            if any(b.contains(c) for b in boxes):
                continue
        out.append((x0, y0, x1, y1, w[4]))
    return out


def CC_prep_words(ws):
    """Minus sign ko number se jod do: '-' '33.00' -> '-33.00', '33.00' '-' -> '33.00-'."""
    ws = [(w[0], w[1], w[2], w[3], re.sub(r"[\u2212\u2013\u2014\u2010\u2011]", "-", w[4])) for w in ws]
    out, i = [], 0
    while i < len(ws):
        w = ws[i]
        if w[4] in CC_SIGN_TOKENS and i + 1 < len(ws) and CC_NUM_START.match(ws[i + 1][4]):
            n = ws[i + 1]
            out.append((w[0], min(w[1], n[1]), n[2], max(w[3], n[3]), w[4] + n[4]))
            i += 2
            continue
        if w[4] == "-" and out and CC_AMOUNT_RE.match(out[-1][4]) and not out[-1][4].endswith("-"):
            p = out[-1]
            out[-1] = (p[0], p[1], w[2], p[3], p[4] + "-")
            i += 1
            continue
        out.append(w)
        i += 1
    return out


def CC_is_footer_line(text):
    return any(m in text for m in CC_FOOTER_MARKERS)


# ------------------------------------------------------------------
# Header detection -> (cut_y, type_x, x_limit)
# ------------------------------------------------------------------
def CC_try_band(words, y_top, y_bottom):
    band = [w for w in words if y_top <= w[1] <= y_bottom]
    date_words = sorted([w for w in band if CC_norm(w[4]) in CC_DATE_TOKENS], key=lambda w: w[0])
    amount_words = [w for w in band if CC_norm(w[4]) in CC_AMOUNT_TOKENS]
    if len(date_words) < 2 or not amount_words:
        return None

    d1, d2 = date_words[0], date_words[1]
    desc_words = [w for w in band if CC_norm(w[4]) in CC_DESC_TOKENS and w[0] > d2[0]]
    if not desc_words:
        return None
    desc_w = min(desc_words, key=lambda w: w[0])
    # Amount: description ke baad wala, left se pehla (receipt ka "Amount" ho to bhi masla nahi)
    after_desc = [w for w in amount_words if w[0] > desc_w[0]]
    if not after_desc:
        return None
    amount_w = min(after_desc, key=lambda w: w[0])

    type_words = [w for w in band if CC_norm(w[4]) in CC_TYPE_TOKENS
                  and desc_w[0] + 20 < w[0] < amount_w[0]]
    type_x = min(w[0] for w in type_words) if type_words else None

    header_words = [d1, d2, desc_w, amount_w] + type_words
    header_words += [w for w in band if CC_norm(w[4]) in CC_DATE_PREFIX
                     and any(d[0] - 40 <= w[0] <= d[2] for d in (d1, d2))]
    cut_y = max(w[1] for w in header_words) + 2
    x_limit = amount_w[2] + CC_X_MARGIN
    return cut_y, type_x, x_limit


def CC_find_header(page):
    words, _ = CC_get_words(page)
    amounts = sorted([w for w in words if CC_norm(w[4]) in CC_AMOUNT_TOKENS], key=lambda w: w[1])
    for aw in amounts:
        y = aw[1]
        for top, bottom in ((y - 14, y + 3), (y - 3, y + 14)):
            result = CC_try_band(words, top, bottom)
            if result:
                return result
    return None, None, None


# ------------------------------------------------------------------
# Line parsing:  [date] [date] [description ...] [amount]
# ------------------------------------------------------------------
def CC_read_date(toks, i):
    """Current index se date read karta hai (1, 2 ya 3 tokens).
    Supports: Feb 28 | Feb 28, 2026 | 02/28/2026 | 13/11 | 2026-02-28"""
    if i >= len(toks):
        return None, i

    t = toks[i][4].rstrip(",")
    if CC_DATE_RE.match(t):
        return t, i + 1

    if i + 1 < len(toks):
        t2 = t + " " + toks[i + 1][4].rstrip(",")
        if CC_DATE_RE.match(t2):
            return t2, i + 2

    if i + 2 < len(toks):
        t3 = t + " " + toks[i + 1][4].rstrip(",") + " " + toks[i + 2][4].rstrip(",")
        if CC_DATE_RE.match(t3):
            return t3, i + 3

    return None, i


def CC_parse_line(ws, cut_x):
    """Transaction row parse karta hai. REF.# ho ya na ho, pehli 2 dates
    Transaction Date / Posting Date maani jati hain.
    Amount na mile to bhi row banti hai (Amount=None), agli wrapped line se amount judega."""

    # ---------------- FIRST DATE ----------------
    d1 = None
    i = 0
    while i < len(ws):
        d, next_i = CC_read_date(ws, i)
        if d:
            d1 = d
            i = next_i
            break
        i += 1

    if d1 is None:
        return None

    # ---------------- SECOND DATE ----------------
    d2 = None
    j = i
    while j < len(ws):
        d, next_j = CC_read_date(ws, j)
        if d:
            d2 = d
            i = next_j
            break
        j += 1

    if d2 is None:
        return None

    # ---------------- DESCRIPTION + AMOUNT ----------------
    rest = ws[i:]
    if not rest:
        return None

    amount_idx = None
    for k in range(len(rest) - 1, -1, -1):
        if CC_AMOUNT_RE.match(rest[k][4].strip()):
            amount_idx = k
            break

    # CHANGED (3/4): amount mandatory nahi. Na mile to None (amount agli line par ho sakti hai)
    amount = rest[amount_idx][4] if amount_idx is not None else None
    desc_words = rest[:amount_idx]      # amount_idx None ho to poori rest (slice [:None])

    # Type / category column remove
    if cut_x is not None:
        desc_words = [w for w in desc_words if w[0] < cut_x]

    description = " ".join(w[4] for w in desc_words).strip()

    if not description:
        return None

    desc_x = desc_words[0][0] if desc_words else None

    rec = {
        "Transaction Date": d1,
        "Posting Date": d2,
        "Description": description,
        "Amount": amount,
    }
    return rec, desc_x


def CC_extract_with_lines(page, cut_y, type_x, x_limit, debug=False):
    cut_x = type_x - 8 if type_x is not None else None

    records = []
    last = None
    last_y = None
    desc_x = None
    wraps = 0
    unparsed = []

    for line in CC_get_lines(CC_page_words(page, cut_y, x_limit)):

        ws = CC_prep_words(line["words"])
        text = " ".join(w[4] for w in ws)

        if debug:
            print(f"   LINE y={line['y']:.1f}: {text}")

        # FOOTER
        if CC_is_footer_line(text.lower()):
            break

        # TRY TRANSACTION
        parsed = CC_parse_line(ws, cut_x)

        if parsed:
            last = parsed[0]
            desc_x = parsed[1]
            records.append(last)
            last_y = line["y"]
            wraps = 0
            if debug:
                print("   ACCEPT:", last)
            continue

        # WRAPPED DESCRIPTION
        if (
            last is not None
            and last_y is not None
            and (line["y"] - last_y) <= CC_MAX_WRAP_GAP
            and wraps < CC_MAX_WRAP_LINES
            and ":" not in text
        ):
            body = ws

            # Agar amount next line par hai
            if (
                last["Amount"] is None
                and body
                and CC_AMOUNT_RE.match(body[-1][4])
            ):
                last["Amount"] = body[-1][4]
                body = body[:-1]

            # Type column remove
            if cut_x is not None:
                body = [w for w in body if w[0] < cut_x]

            # Description alignment
            ok_x = (
                desc_x is None
                or (body and body[0][0] >= desc_x - CC_WRAP_X_TOL)
            )

            # Wrapped line date se start na ho
            if (
                body
                and ok_x
                and not CC_DATE_RE.match(body[0][4].rstrip(","))
            ):
                extra = " ".join(w[4] for w in body)
                last["Description"] = (last["Description"] + " " + extra).strip()
                last_y = line["y"]
                wraps += 1
                continue

        # UNPARSED
        unparsed.append(text)
        if debug:
            print("   UNPARSED:", text)
        last = None

    # Sirf wo rows jinka amount mila
    records = [r for r in records if r["Amount"] is not None]

    if debug:
        print(f"\n   cut_y={cut_y}, type_x={type_x}, x_limit={x_limit}, rows={len(records)}")
        if unparsed:
            print("\n   UNPARSED LINES:")
            for t in unparsed[:20]:
                print("   ->", t)

    return records


# ------------------------------------------------------------------
# Fallback: find_tables (lines = lattice, text = stream), sirf table ke area mein
# ------------------------------------------------------------------
def CC_clean(cell):
    return re.sub(r"\s+", " ", cell).strip() if cell else ""


def CC_rows_from_table(table):
    records = []
    for row in table.extract():
        cells = [c for c in (CC_clean(c) for c in row) if c]
        if len(cells) < 3:
            continue
        if not CC_DATE_RE.match(cells[0]):
            parts = re.findall(CC_D, cells[0], re.I)
            if len(parts) == 2:
                cells = parts + cells[1:]
        if len(cells) < 4 or not CC_DATE_RE.match(cells[0]) or not CC_DATE_RE.match(cells[1]):
            continue
        if not CC_AMOUNT_RE.match(cells[-1].replace(" ", "")):
            continue
        records.append({"Transaction Date": cells[0], "Posting Date": cells[1],
                        "Description": " ".join(cells[2:-1]), "Amount": cells[-1]})
    return records


def CC_extract_with_tables(page, x_limit=None):
    clip = pymupdf.Rect(0, 0, x_limit or page.rect.width, page.rect.height)
    for strategy in ("lines", "text"):
        try:
            tables = page.find_tables(strategy=strategy, clip=clip).tables
        except Exception:
            continue
        records = []
        for t in tables:
            records.extend(CC_rows_from_table(t))
        if records:
            return records
    return []


# ------------------------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------------------------
def CC_extract_credit_card(path, debug=False):
    """Credit card PDF -> DataFrame
    Columns: Transaction Date, Post Date, Description, Amount
    Dates dd/mm/yyyy, Amount float (negative sign ke saath).
    Payment due date: df.attrs['payment_due_date']"""
    cols = ["Transaction Date", "Posting Date", "Description", "Amount"]

    doc = pymupdf.open(path)
    due = CC_find_payment_due_date(doc)

    transactions, last_type_x, last_x_limit = [], None, None
    for page_num, page in enumerate(doc, 1):
        cut_y, type_x, x_limit = CC_find_header(page)
        if cut_y is None:       # header nahi mila: page ke top se, pichla Type column / x_limit
            cut_y, type_x, x_limit = 0, last_type_x, last_x_limit
        else:
            last_type_x, last_x_limit = type_x, x_limit

        if debug:
            print(f"Page {page_num}")
        records = CC_extract_with_lines(page, cut_y, type_x, x_limit, debug)
        if not records and not CC_get_words(page)[1]:
            records = CC_extract_with_tables(page, x_limit)
        transactions.extend(records)

    # CHANGED (4/4): doc close hone se PEHLE date order detect karo
    dayfirst = CC_detect_dayfirst(
        doc,
        [r["Transaction Date"] for r in transactions]
        + [r["Posting Date"] for r in transactions],
    )
    doc.close()

    df = pd.DataFrame(transactions, columns=cols)

    for col in ("Transaction Date", "Posting Date"):
        df[col] = pd.to_datetime(
            df[col].apply(lambda s: CC_parse_date(s, due, dayfirst))
        ).dt.strftime("%d/%m/%Y")
    df["Amount"] = df["Amount"].apply(CC_to_number)
    df = df.rename(columns={"Posting Date": "Post Date"}).reset_index(drop=True)

    return df


_OCR = None
OCR_DPI = 200


def ocr_words(page, dpi=OCR_DPI, clip=None):
    """Scanned page (ya uska hissa `clip`) -> word tuples, coordinates poore page ke hisaab se."""
    global _OCR
    if _OCR is None:
        _OCR = RapidOCR()

    pix = page.get_pixmap(dpi=dpi, clip=clip, colorspace=pymupdf.csRGB, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, 3)
    result, _ = _OCR(img)

    scale = 72 / dpi
    ox = clip.x0 if clip else 0
    oy = clip.y0 if clip else 0

    words = []
    for box, text, conf in (result or []):
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1 = min(xs) * scale + ox, max(xs) * scale + ox
        y0, y1 = min(ys) * scale + oy, max(ys) * scale + oy

        tokens = str(text).split()
        if not tokens:
            continue

        total = sum(len(t) for t in tokens) + (len(tokens) - 1)
        per_char = (x1 - x0) / max(total, 1)
        cx = x0
        for token in tokens:
            width = len(token) * per_char
            words.append((cx, y0, cx + width, y1, token))
            cx += width + per_char

    return words


# ==========================================================
# SETTINGS
# ==========================================================
COLUMN_NAMES = ["Date", "Description", "Withdraw", "Deposit", "Balance"]

ANCHOR_TEXTS = [
    "transaction details",
    "account activity details",
    "account transactions",
    "transaction history",
    "account activity",
]

BANK_KEYWORDS = {
    "Date": {"date"},
    "Description": {"description", "details", "particulars"},
    "Withdraw": {
        "withdrawal", "withdrawals", "debit", "debits", "debited", "cheque", "cheques"
    },
    "Deposit": {"deposit", "deposits", "credit", "credits", "credited"},
    "Balance": {"balance"},
}

FOOTER_MARKERS = (
    "important:",
    "this statement will be considered correct",
    "foreign currency conversion fee",
    "trademark of",
    "continued on next page",
    "total amount",
    "and/or odi",
    "odi owing",
    "fee - full",
    "item volume rate",
    "volume rate charge",
    "chqs enclosed",
    "cheques enclosed",
    "next statement date",
    "next statement date is",
    # RBC footer
    "please check this account statement",
    "without delay and advise",
    "error or omission",
    "indicate that a cheque",
    "has been successfully",
    "for your records",
    "additional copies will be subject",
    "nominal fee",
    "trademarks of",
    "gst registration",
)
NON_TRANSACTION_MARKERS = (
    "monthly aver",
    "monthly average",
    "monthly min",
    "monthly minimum",
    "dep content",
    "cheque #",
    "cheques #",
)

# Invoice / receipt jaise pages (bank statement nahi)
NON_STATEMENT_MARKERS = (
    "sales order invoice",
    "item description",
    "unit price",
    "ship to address",
    "bill to address",
)

EXACT_WORD_MARKERS = {"no.", "amount", "page"}

MAX_WRAP_GAP = 30
LOW_DPI = 100
HIGH_DPI = 200

_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"

DATE_RE = re.compile(
    rf"^(?:"
    rf"\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?"
    rf"|\d{{1,2}}-\d{{1,2}}(?:-\d{{2,4}})?"
    rf"|\d{{1,2}}\.\d{{1,2}}\.\d{{2,4}}"
    rf"|\d{{4}}-\d{{2}}-\d{{2}}"
    rf"|{_MON}\s*\d{{1,2}}(?:,?\s*\d{{4}})?"
    rf"|\d{{1,2}}\s*{_MON}(?:,?\s*\d{{4}})?"
    rf")$",
    re.I,
)

AMOUNT_RE = re.compile(r"^\(?-?\$?[\d,]+\.\d{2}\)?-?(?:cr|dr)?$", re.I)

PERIOD_LINE_RE = re.compile(
    rf"\b{_MON}\s*\d{{1,2}},?\s*\d{{4}}.{{0,10}}\b{_MON}\s*\d{{1,2}},?\s*\d{{4}}",
    re.I,
)

_M = r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_SEP = r"(?:to|-|\u2013|\u2014)"

P_SLASH = re.compile(
    rf"{_M}\s*(\d{{1,2}})/(\d{{2}})\s*{_SEP}\s*{_M}\s*(\d{{1,2}})/(\d{{2}})",
    re.I,
)
P_RANGE = re.compile(
    rf"{_M}\s*(\d{{1,2}})(?:,?\s*(\d{{4}}))?\s*{_SEP}\s*{_M}\s*(\d{{1,2}}),?\s*(\d{{4}})",
    re.I,
)
P_ADJ = re.compile(
    rf"{_M}\s*(\d{{1,2}}),?\s*(\d{{4}})\s+{_M}\s*(\d{{1,2}}),?\s*(\d{{4}})",
    re.I,
)
P_END = re.compile(rf"period\s+ending\s+{_M}\s*(\d{{1,2}}),?\s*(\d{{4}})", re.I)

MON = {
    month: index
    for index, month in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        1,
    )
}

STRIP = "()$:, ."
MONTH_FIX = {
    "lan": "jan", "ian": "jan", "1an": "jan", "jam": "jan",
    "feh": "feb", "fe6": "feb", "fcb": "feb",
    "jui": "jul", "jut": "jul", "auq": "aug", "aua": "aug",
    "sop": "sep", "0ct": "oct", "oc7": "oct",
    "n0v": "nov", "dcc": "dec", "dee": "dec", "de0": "dec",
}
_DIGIT_FIX = str.maketrans("OoIlSsZB", "00115528")


def fix_ocr_date(text):
    """OCR ki aam ghaltiyan theek karo: 'lan O2' -> 'jan 02'."""
    m = re.match(r"^([A-Za-z0-9]{3,4})\.?\s*([0-9OoIlSsZB]{1,2})(\b.*)$", text)
    if not m:
        return text
    mon = MONTH_FIX.get(m[1].lower(), m[1].lower())
    if mon[:3] not in MON:
        return text
    return f"{mon} {m[2].translate(_DIGIT_FIX)}{m[3]}"
DICT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES


# ==========================================================
# MODULE LEVEL HELPERS
# ==========================================================
def is_non_statement(text_lower):
    return any(marker in text_lower for marker in NON_STATEMENT_MARKERS)


def amount_clusters(words, gap=25):
    """Amount words ko unki horizontal position ke hisaab se columns mein group karo."""
    amounts = sorted(
        [w for w in words if AMOUNT_RE.fullmatch(str(w[4]).replace(" ", ""))],
        key=lambda w: w[2],
    )

    if not amounts:
        return []

    clusters = [[amounts[0]]]
    for word in amounts[1:]:
        if word[2] - clusters[-1][-1][2] > gap:
            clusters.append([word])
        else:
            clusters[-1].append(word)

    return clusters


def infer_bounds(words):
    """Header ke baghair 3 amount columns se Withdraw/Deposit/Balance bounds infer karo."""
    clusters = amount_clusters(words)
    if len(clusters) != 3:
        return None

    right_edges = [
        sorted(word[2] for word in cluster)[len(cluster) // 2]
        for cluster in clusters
    ]
    left_edges = [min(word[0] for word in cluster) for cluster in clusters]

    boundary_1 = (
        (right_edges[0] + left_edges[1]) / 2
        if left_edges[1] > right_edges[0]
        else right_edges[0] + (right_edges[1] - right_edges[0]) / 4
    )
    boundary_2 = (
        (right_edges[1] + left_edges[2]) / 2
        if left_edges[2] > right_edges[1]
        else right_edges[1] + (right_edges[2] - right_edges[1]) / 4
    )

    return {
        "Date": (0, 0),
        "Description": (0, left_edges[0] - 5),
        "Withdraw": (left_edges[0] - 5, boundary_1),
        "Deposit": (boundary_1, boundary_2),
        "Balance": (boundary_2, 10000),
    }


# ==========================================================
# MAIN FUNCTION
# ==========================================================
def extract_bank_statement(path, fill_dates=False, debug=False):

    def dbg(*args):
        if debug:
            print("[DBG]", *args)

    INT_AMOUNT_RE = re.compile(r"^\(?-?\$?\d{1,3}(?:,\d{3})*\)?$|^\(?-?\$?\d+\)?$")
    # 1 decimal wali amounts (774.9, 5,198.9, 11.5) - kuch banks trailing zero hata dete hain
    ANY_DEC_RE = re.compile(r"^\(?-?\$?(?:\d{1,3}(?:,\d{3})+|\d+)\.\d+\)?-?(?:cr|dr)?$", re.I)
    ANY_AMOUNT_RE = re.compile(
        f"(?:{AMOUNT_RE.pattern})|(?:{INT_AMOUNT_RE.pattern})|(?:{ANY_DEC_RE.pattern})",
        AMOUNT_RE.flags,
    )
    int_state = {"allow": False}

    # TD overdraft suffix: 341.07OD  (digit ke foran baad OD)
    OD_RE = re.compile(r"(?<=\d)OD$", re.I)

    # Un sections/tables ke markers jo transaction table ke baad aate hain (TD fee + overdraft tables)
    EXTRA_NON_TXN_MARKERS = (
        "account/transaction type",
        "overdraft protection service",
        "fees paid",
        "account issued by",
        "please ensure that you report",   # TD disclaimer
    )

    # Table ki aakhri row: "Total 15,235.75 13,287.28"
    TABLE_END_RE = re.compile(r"^\s*total(?:\s+-?\$?[\d,]+\.\d{2}){1,3}\s*$", re.I)

    def is_amount_value(value):
        value = OD_RE.sub("", str(value).replace(" ", ""))
        if AMOUNT_RE.fullmatch(value):
            return True
        return int_state["allow"] and bool(
            INT_AMOUNT_RE.fullmatch(value) or ANY_DEC_RE.fullmatch(value)
        )

    # ------------------------------------------------------
    # STATEMENT PERIOD
    # ------------------------------------------------------
    def mk(month, day, year):
        try:
            return datetime(int(year), MON[month[:3].lower()], int(day))
        except (ValueError, KeyError, TypeError):
            return None

    def find_period(doc, first_text):

        texts = [first_text]
        if len(doc) > 1:
            texts.append(page_text(1))

        for text in texts:
            text = fix_ocr_date(text)

            match = P_SLASH.search(text)
            if match:
                start_date = mk(match[1], match[2], 2000 + int(match[3]))
                end_date = mk(match[4], match[5], 2000 + int(match[6]))
                if start_date and end_date:
                    return start_date, end_date

            match = P_RANGE.search(text)
            if match:
                end_date = mk(match[4], match[5], match[6])
                if end_date:
                    start_year = int(match[3]) if match[3] else end_date.year
                    start_date = mk(match[1], match[2], start_year)
                    if start_date and not match[3] and start_date > end_date:
                        start_date = mk(match[1], match[2], start_year - 1)
                    if start_date:
                        return start_date, end_date

            match = P_ADJ.search(text)
            if match:
                start_date = mk(match[1], match[2], match[3])
                end_date = mk(match[4], match[5], match[6])
                if start_date and end_date:
                    return start_date, end_date

            match = P_END.search(text)
            if match:
                end_date = mk(match[1], match[2], match[3])
                if end_date:
                    return None, end_date

        match = re.search(r"\b(20\d{2})\b", first_text)
        return (None, datetime(int(match.group(1)), 12, 31)) if match else (None, None)

    # ------------------------------------------------------
    # LINES
    # ------------------------------------------------------
    def get_lines(words, tol=5):
        """Words ko baseline ke qareeb group karo; 5pt font-size difference ko handle karta hai."""
        sorted_words = sorted(words, key=lambda w: (w[1] + w[3]) / 2)
        lines = []

        for word in sorted_words:
            center_y = (word[1] + word[3]) / 2

            if lines and abs(lines[-1]["y"] - center_y) <= tol:
                line = lines[-1]
                line["words"].append(word)
                line["n"] += 1
                line["sum"] += center_y
                line["y"] = line["sum"] / line["n"]
            else:
                lines.append({"y": center_y, "words": [word], "n": 1, "sum": center_y})

        for line in lines:
            line["words"].sort(key=lambda w: w[0])

        return lines

    def vertical_boxes(page_dict):
        boxes = []
        for block in page_dict["blocks"]:
            for line in block.get("lines", ()):
                # Sirf asli vertical text (narrow box). Diagonal watermark ka bbox
                # bada hota hai aur uske andar ke amount columns delete ho jate the.
                if abs(line["dir"][1]) > 0.9:
                    rect = pymupdf.Rect(line["bbox"])
                    if rect.width < 40:
                        boxes.append(rect)
        return boxes

    # ------------------------------------------------------
    # HEADER DETECTION
    # ------------------------------------------------------
    def find_anchor_y(page, text_lower):
        for anchor in ANCHOR_TEXTS:
            if anchor in text_lower:
                hits = page.search_for(anchor)
                if hits:
                    return hits[0].y1
        return 0

    def match_header(words, date_words, tol):
        for date_word in date_words:
            date_y = (date_word[1] + date_word[3]) / 2
            band = [
                word for word in words
                if abs(((word[1] + word[3]) / 2) - date_y) <= tol
            ]

            positions = {}
            header_bottom = date_word[3]

            for column, keys in BANK_KEYWORDS.items():
                candidates = []
                for word in band:
                    token = word[4].lower().strip(STRIP)
                    parts = re.split(r"[/&]", token)
                    if any(part.strip(STRIP) in keys for part in parts):
                        candidates.append(word)

                if candidates:
                    best = min(candidates, key=lambda word: word[0])
                    positions[column] = best[0]
                    header_bottom = max(header_bottom, best[3])

            if len(positions) == 5:
                return header_bottom, positions

        return None, None

    def find_header(page, words, text_lower):
        anchor_y = find_anchor_y(page, text_lower)
        date_words = [word for word in words if word[4].strip().lower() == "date"]

        if date_words:
            for tolerance in (8, 12, 18, 25):
                header_bottom, positions = match_header(words, date_words, tolerance)
                if positions:
                    return anchor_y, header_bottom, positions

        return anchor_y, None, None

    def build_bounds(positions):
        if not positions:
            return None

        items = sorted(positions.items(), key=lambda item: item[1])
        bounds = {}

        for index, (column, x_position) in enumerate(items):
            right = items[index + 1][1] - 5 if index + 1 < len(items) else 10000
            bounds[column] = (x_position - 5, right)

        first_column = items[0][0]
        bounds[first_column] = (0, bounds[first_column][1])
        return bounds

    # ------------------------------------------------------
    # FOOTER / HEADER CHECKS
    # ------------------------------------------------------
    def is_footer(tokens):
        text = " ".join(tokens)

        if (
            "number of items processed" in text
            or "number of cheques" in text
            or "security tip" in text
        ):
            return True

        # Page ke bottom par akela "continued" / "(continued)"
        if tokens and all(t.strip("()") == "continued" for t in tokens):
            return True

        if any(marker in text for marker in FOOTER_MARKERS):
            return True
        if "chqs" in tokens and "enclosed" in tokens:
            return True
        # "No. of Debits | Total Amount - Debits | No. of Credits ..." summary row
        if "no." in tokens and "of" in tokens and (
            "debits" in tokens or "credits" in tokens
        ):
            return True
        if "next" in tokens and "statement" in tokens and "date" in tokens:
            return True

        token_set = set(tokens)
        if {"item", "volume", "rate"} <= token_set:
            return True

        return bool(EXACT_WORD_MARKERS & token_set) and len(tokens) <= 4

    def is_non_transaction_section(raw):
        low = raw.lower()
        return (
            any(marker in low for marker in NON_TRANSACTION_MARKERS)
            or any(marker in low for marker in EXTRA_NON_TXN_MARKERS)
        )

    def is_repeated_header(tokens):
        token_set = set(tokens)

        if "date" in token_set and (
            "description" in token_set or "details" in token_set or "particulars" in token_set
        ):
            return True
        if "cheques" in token_set and "debits" in token_set:
            return True
        if "cheque" in token_set and "debit" in token_set:
            return True
        if "deposits" in token_set and "credits" in token_set:
            return True
        if "deposit" in token_set and "credit" in token_set:
            return True

        header_words = {
            "date", "description", "details", "particulars", "withdrawal", "withdrawals",
            "debit", "debits", "deposit", "deposits", "credit", "credits", "balance",
        }
        return len(token_set) <= 5 and len(token_set & header_words) >= 3

    def has_amount(record):
        return any(
            record[column] and is_amount_value(record[column])
            for column in ("Withdraw", "Deposit", "Balance")
        )

    def clean_transaction_record(record):
        """Description normalize karo aur teeno amount columns validate karo.

        Amount column mein gira hua non-amount text (jaise description ka overflow)
        ab chupke se delete nahi hota, balkay description mein wapas jud jata hai.
        Khali-description wali row (page number "1 of 1") mein overflow nahi jodte.
        """
        desc_parts = [str(record["Description"])]

        for column in ("Withdraw", "Deposit", "Balance"):
            valid, overflow = [], []
            for value in str(record[column]).split():
                (valid if is_amount_value(value) else overflow).append(value)
            record[column] = " ".join(valid)

            if str(record["Description"]).strip():
                desc_parts.extend(
                    w for w in overflow
                    if re.search(r"[A-Za-z]", w) and w.lower() not in ("cr", "dr", "od")
                )

        text = re.sub(r"[\u200b-\u200f\u2060\ufeff]", "", " ".join(desc_parts))
        record["Description"] = re.sub(r"\s+", " ", text).strip()
        return record

    def normalize_date_candidate(candidate):
        candidate = str(candidate).strip()

        # Jan3 1 / Jan 3 1 / Dec2 1 -> Jan 31 / Jan 31 / Dec 21
        m = re.match(r"^([A-Za-z]{3,9})\s*(\d)\s*(\d)$", candidate)
        if m:
            month = m.group(1)
            day = m.group(2) + m.group(3)

            if 1 <= int(day) <= 31:
                candidate = f"{month} {day}"

        candidate = re.sub(r"\s*([/.-])\s*", r"\1", candidate)
        candidate = re.sub(r"\s*,\s*", ", ", candidate)
        candidate = re.sub(r"\s+", " ", candidate)
        candidate = candidate.strip(" ,;:()[]")

        return fix_ocr_date(candidate)

    # ------------------------------------------------------
    # DATE DETECTION
    # ------------------------------------------------------
    def looks_like_real_date(candidate):

        return bool(
            re.search(r"[A-Za-z]", candidate)
            or re.search(r"\d[/.-]\d", candidate)
        )

    def find_date_in_tokens(indexed_tokens, strict=False):
        """Token list se 1-4 words wali date aur uske original indexes find karo.

        strict=True (fallback) mein date sirf row ke bilkul shuru mein maani jati hai,
        taake description ke andar ka koi token date samajh kar nikal na jaye.
        """
        texts = [text for _, text, _ in indexed_tokens]

        for token_count in (4, 3, 2, 1):
            first_real = next(
                (k for k, t in enumerate(texts) if re.search(r"[A-Za-z0-9]", t)), 0
            )
            for start_index in range(len(texts) - token_count + 1):
                if strict and start_index != first_real:
                    continue

                raw_candidate = " ".join(texts[start_index:start_index + token_count])
                candidate = normalize_date_candidate(raw_candidate)

                if not DATE_RE.fullmatch(candidate):
                    continue
                if strict and not looks_like_real_date(candidate):
                    continue

                indexes = {
                    original_index
                    for _, _, original_index in indexed_tokens[start_index:start_index + token_count]
                }
                return candidate, indexes

        return "", set()

    def extract_date_from_row(row_words, date_bounds=None, amount_left=None):
        """Pehle Date column mein date dhoondo, phir poori row mein STRICT fallback.

        Fallback sirf amount columns se LEFT wale tokens par chalta hai, warna
        amounts jaise 12.50 / 5-00 date samajh kar nikal jate hain aur
        Debit/Credit gayab ho jata hai.

        Returns: (date_value, date_indexes, found_in_date_column)
        """
        indexed_row = [
            (item[0], str(item[1]).strip(), index)
            for index, item in enumerate(row_words)
        ]

        if date_bounds:
            left, right = date_bounds
            date_column_tokens = [
                item for item in indexed_row if left <= item[0] < right
            ]
            date_value, date_indexes = find_date_in_tokens(date_column_tokens)
            if date_value:
                return date_value, date_indexes, True

        fallback_tokens = (
            [item for item in indexed_row if item[0] < amount_left]
            if amount_left is not None
            else indexed_row
        )
        date_value, date_indexes = find_date_in_tokens(fallback_tokens, strict=True)
        return date_value, date_indexes, False

    def build_record(row_words, skip_indexes, bounds):
        """Row ke words ko column bounds ke mutabiq record mein taqseem karo."""
        record = {column: [] for column in COLUMN_NAMES}
        amount_cols = ("Withdraw", "Deposit", "Balance")

        for index, (center_x, text, x0, x1) in enumerate(row_words):
            if index in skip_indexes:
                continue

            target = None

            if is_amount_value(text):
                best_overlap = 0
                for column in amount_cols:
                    if column not in bounds:
                        continue
                    left, right = bounds[column]
                    overlap = min(x1, right) - max(x0, left)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        target = column

            if target is None:
                for column, (left, right) in bounds.items():
                    if left <= center_x < right:
                        target = column
                        break

            if target is not None:
                record[target].append(text)

        record = {
            column: " ".join(values).strip()
            for column, values in record.items()
        }
        return clean_transaction_record(record)

    # ======================================================
    # OPEN PDF + WORD CACHE
    # ======================================================
    doc = pymupdf.open(path)

    if len(doc) == 0:
        doc.close()
        return pd.DataFrame(columns=COLUMN_NAMES)

    cache = {}

    def is_scanned(native_words):
        # Native text ko hamesha priority do.
        return len(native_words) == 0

    def ocr_table_only(page):
        low = ocr_words(page, dpi=LOW_DPI)
        if not low:
            return []

        low_text = " ".join(word[4] for word in low).lower()
        _, header_bottom, positions = find_header(page, low, low_text)

        # Header mila: sirf table/header se footer tak high-resolution OCR.
        if positions is not None:
            date_ys = [
                word[1] for word in low
                if word[4].strip().lower() == "date"
                and abs(word[3] - header_bottom) < 40
            ]
            top = (min(date_ys) if date_ys else header_bottom - 15) - 6

            bottom = page.rect.y1
            for line in get_lines([word for word in low if word[1] > header_bottom]):
                line_text = " ".join(str(word[4]).lower() for word in line["words"])
                if (
                    any(marker in line_text for marker in FOOTER_MARKERS)
                    or any(marker in line_text for marker in NON_TRANSACTION_MARKERS)
                ):
                    bottom = min(page.rect.y1, line["words"][0][3] + 4)
                    break

            clip = pymupdf.Rect(page.rect.x0, max(top, 0), page.rect.x1, bottom)
            return ocr_words(page, dpi=HIGH_DPI, clip=clip)

        # Header nahi: invoice/receipt ho to heavy OCR nahi.
        if is_non_statement(low_text):
            return low

        # Bank table ki pehchan: amount columns aur repeated amount values.
        amount_count = sum(
            1 for word in low
            if AMOUNT_RE.fullmatch(str(word[4]).replace(" ", ""))
        )
        if 1 <= len(amount_clusters(low)) <= 3 and amount_count >= 3:
            return ocr_words(page, dpi=HIGH_DPI)

        return low


    # ------------------------------------------------------
    # NATIVE WORDS (fragmented text layer fix)
    # ------------------------------------------------------
    def rebuilt_words(page, gap_tol=1.0, row_tol=2.0):
        """Poore page ke chars se words dobara banao.

        Kuch PDFs (jaise TD) mein text tukron mein hota hai: words ke beech ghalat
        jagah extra space chars aur lines beech se toot jati hain ("Descri pt",
        "MA R06"), is liye page.get_text("words") 'Date' ko 'Da' + 'te' bana deta
        hai aur header detect nahi hota. Yahan space chars ignore karke, chars ko
        y-row ke hisab se jor kar sirf asli horizontal gap (> gap_tol) par word
        todte hain. Vertical/diagonal text yahan shamil nahi (wo waise bhi filter
        hota hai)."""
        raw = page.get_text("rawdict", flags=DICT_FLAGS)
        chars = []
        for block in raw["blocks"]:
            for line in block.get("lines", ()):
                if abs(line["dir"][1]) > 0.5:
                    continue
                for span in line["spans"]:
                    for c in span["chars"]:
                        if c["c"].strip():
                            chars.append((*c["bbox"], c["c"]))

        chars.sort(key=lambda c: (c[1] + c[3]) / 2)
        rows = []
        for c in chars:
            yc = (c[1] + c[3]) / 2
            if rows and abs(rows[-1][0] - yc) <= row_tol:
                rows[-1][1].append(c)
            else:
                rows.append([yc, [c]])

        words = []
        for _, row in rows:
            row.sort(key=lambda c: c[0])
            group = [row[0]]
            for prev, cur in zip(row, row[1:]):
                if cur[0] - prev[2] > gap_tol:
                    words.append(group)
                    group = [cur]
                else:
                    group.append(cur)
            words.append(group)

        return [
            (
                min(c[0] for c in g), min(c[1] for c in g),
                max(c[2] for c in g), max(c[3] for c in g),
                "".join(c[4] for c in g),
            )
            for g in words
        ]

    def native_words(page):
        """Normal get_text('words'); lekin text layer fragmented ho to rebuilt words."""
        default = page.get_text("words")
        if len(default) < 20:
            return default
        try:
            rebuilt = rebuilt_words(page)
        except Exception:
            return default
        # Fragmented PDF mein rebuilt words ki tadad default se bohat kam hoti hai.
        if rebuilt and len(default) > 1.25 * len(rebuilt):
            return rebuilt
        return default

    def get_words(page):
        page_number = page.number

        if page_number not in cache:
            native = native_words(page)

            if is_scanned(native):
                cache[page_number] = (ocr_table_only(page), True)
            else:
                # IMPORTANT: Native text available ho to OCR usay kabhi replace nahi karega.
                cache[page_number] = (native, False)

        return cache[page_number]

    def page_text(page_index):
        return " ".join(word[4] for word in get_words(doc[page_index])[0])

    # ------------------------------------------------------
    # FIRST PAGE: FULL PAGE OCR FOR STATEMENT PERIOD
    # ------------------------------------------------------
    first_words, first_is_ocr = get_words(doc[0])

    if first_is_ocr:
        first_full_words = ocr_words(doc[0], dpi=LOW_DPI)
        first_text = " ".join(
            str(word[4]) for word in sorted(
                first_full_words, key=lambda word: (round(word[1] / 4), word[0])
            )
        )
    else:
        first_text = " ".join(
            str(word[4]) for word in sorted(
                first_words, key=lambda word: (round(word[1] / 4), word[0])
            )
        )

    # First page par header miss ho to aglay pages ka detected header use hoga.
    layout_cache = {}
    document_positions = None

    for scan_page in doc:
        scan_words, _ = get_words(scan_page)
        if not scan_words:
            continue

        scan_text_lower = " ".join(str(word[4]) for word in scan_words).lower()
        layout = find_header(scan_page, scan_words, scan_text_lower)
        layout_cache[scan_page.number] = layout

        _, _, found_positions = layout
        if found_positions is not None:
            document_positions = found_positions
            break

    # Agar poori PDF mein header detect nahi hua, amount columns ko all pages se infer karo.
    document_inferred_bounds = None
    if document_positions is None:
        document_words = []
        for scan_page in doc:
            scan_words, _ = get_words(scan_page)
            document_words.extend(scan_words)
        document_inferred_bounds = infer_bounds(document_words)

    start, end = find_period(doc, first_text)
    # Period na mile (scanned) to PDF mein jo ek hi saal ho wo use karo
    date_end = end
    if date_end is None:
        years = {
            int(y)
            for i in range(len(doc))
            for y in re.findall(r"\b(20\d{2})\b", page_text(i))
        }
        if len(years) == 1:
            date_end = datetime(years.pop(), 12, 31)

    # Year-less dates ko row order mein resolve karne ke liye state.
    # Starting year hamesha statement ke START date se aayega.
    date_year_state = {
        "year": start.year if start is not None else (end.year if end is not None else None),
        "last_month_day": (start.month, start.day) if start is not None else None,
        "last_date": start,
    }

    def parse_statement_date(value):
        """Year-less transaction dates ko statement start se chronological order mein resolve karo."""
        value = normalize_date_candidate(value)
        if not value or not DATE_RE.fullmatch(value):
            return pd.NaT

        # Explicit year ho to usay bilkul waise hi rakho.
        has_explicit_year = bool(
            re.search(r"\b20\d{2}\b", value)
            or re.search(r"[/.-]\d{2,4}$", value)
            or re.search(r"\b\d{4}$", value)
        )
        if has_explicit_year:
            parsed = CC_parse_date(value, date_end)
            if not pd.isna(parsed):
                date_year_state["year"] = parsed.year
                date_year_state["last_month_day"] = (parsed.month, parsed.day)
                date_year_state["last_date"] = parsed
            return parsed

        # Month/day ko current statement year mein parse karo.
        current_year = date_year_state["year"]
        if current_year is None:
            return CC_parse_date(value, date_end)

        candidate = CC_parse_date(value, datetime(current_year, 12, 31))
        if pd.isna(candidate):
            return pd.NaT

        month_day = (candidate.month, candidate.day)
        previous_month_day = date_year_state["last_month_day"]

        # Dates ascending order mein hain: month/day peeche jaye to naya year.
        if previous_month_day is not None and month_day < previous_month_day:
            current_year += 1
            candidate = CC_parse_date(value, datetime(current_year, 12, 31))
            if pd.isna(candidate):
                return pd.NaT

        date_year_state["year"] = current_year
        date_year_state["last_month_day"] = month_day
        date_year_state["last_date"] = candidate
        return candidate

    transactions = []
    last_positions = None

    # ======================================================
    # PROCESS PAGES
    # ======================================================
    try:
        for page in doc:
            words, is_ocr = get_words(page)
            if not words:
                continue

            text_lower = " ".join(str(word[4]) for word in words).lower()

            # Invoice / receipt page: skip.
            if is_non_statement(text_lower):
                continue

            # Pre-scan mein milne wala header layout reuse karo.
            if page.number in layout_cache:
                anchor_y, header_bottom, positions = layout_cache[page.number]
            else:
                anchor_y, header_bottom, positions = find_header(page, words, text_lower)

            header_found = positions is not None

            if header_found:
                last_positions = positions
                bounds = build_bounds(positions)
            else:
                # Header nahi mila: anchor ke baad se data read karo.
                header_bottom = anchor_y or 0

                if last_positions is not None:
                    bounds = build_bounds(last_positions)
                elif document_positions is not None:
                    bounds = build_bounds(document_positions)
                elif document_inferred_bounds is not None:
                    bounds = document_inferred_bounds
                else:
                    bounds = infer_bounds(words)

                if bounds is None:
                    continue

            if not bounds:
                continue

            vertical_word_boxes = [] if is_ocr else vertical_boxes(
                page.get_text("dict", flags=DICT_FLAGS)
            )

            # ---------------- filter words ----------------
            usable_words = []
            for word in words:
                if word[1] < header_bottom:
                    continue

                if vertical_word_boxes:
                    center = pymupdf.Point(
                        (word[0] + word[2]) / 2,
                        (word[1] + word[3]) / 2,
                    )
                    if any(box.contains(center) for box in vertical_word_boxes):
                        continue

                usable_words.append(word)

            started = False
            strict_seen = False   # is page par decimals wali asli amount wali row mil chuki hai
            last_record = None
            last_y = None

            # ---------------- process lines ----------------
            page_lines = get_lines(usable_words)
            for li, line in enumerate(page_lines):
                y = line["y"]
                # (center_x, text, x0, x1)
                row_words = [
                    ((word[0] + word[2]) / 2, word[4], word[0], word[2])
                    for word in line["words"]
                ]
                tokens = [str(item[1]).strip().lower() for item in row_words]
                raw = " ".join(str(item[1]).strip() for item in row_words)

                # Total row ke baad main table khatam
                if started and TABLE_END_RE.match(raw):
                    dbg(f"p{page.number + 1} BREAK table end |", raw)
                    break

                # TD header box ("Branch No. Account No.") transaction nahi
                if re.search(r"branch\s*no\.?.*account\s*no", raw, re.I):
                    dbg(f"p{page.number + 1} SKIP statement header box |", raw)
                    continue

                # TD fee table: "TRANSACTIONS 21X1.25=$26.25 ..." / "Rebate Balance Waived Fees"
                if re.search(
                    r"\d+\s*x\s*\$?\d+\.\d{2}\s*=|rebate\s+balance|waived\s+fees", raw, re.I
                ):
                    dbg(f"p{page.number + 1} BREAK fee table |", raw)
                    break

                # Cheque-image pages: "Serial #: 648 Amount: $192.77" transaction nahi hai
                if re.search(r"\bserial\s*#", raw, re.I) or re.match(
                    r"^\s*amount\s*:\s*\$?\s*[\d,]+(?:\.\d+)?\s*$", raw, re.I
                ):
                    dbg(f"p{page.number + 1} SKIP cheque-image serial line |", raw)
                    continue

                # Cheque-image pages (BMO): "Cheque #520   5,000.00" / "ISN: 6518014337"
                if re.match(r"^\s*cheque\s*#\s*\d+\s+\$?[\d,]+(?:\.\d+)?\s*$", raw, re.I) or re.match(
                    r"^\s*isn\s*:\s*\d+\s*$", raw, re.I
                ):
                    dbg(f"p{page.number + 1} SKIP cheque-image header line |", raw)
                    continue

                if is_non_transaction_section(raw):
                    dbg(f"p{page.number + 1} BREAK non-transaction section:",
                        [m for m in tuple(NON_TRANSACTION_MARKERS) + EXTRA_NON_TXN_MARKERS
                         if m in raw.lower()], "|", raw)
                    break

                # Dynamic page/footer filter (standalone page numbers, combined OCR footers).
                page_number_text = re.sub(
                    r"^[\s\-–—|]+|[\s\-–—|]+$", "", raw.strip()
                )
                page_number_text = re.sub(r"\s+", " ", page_number_text).strip()
                upper_footer_text = page_number_text.upper()

                page_number_pattern = bool(re.fullmatch(
                    r"(?:PAGE\s*)?\d+(?:\s*(?:OF|/)\s*\d+)?",
                    upper_footer_text,
                ))

                has_footer_code = bool(
                    re.search(r"\b(?=[A-Z0-9]{5,}\b)(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]+\b", upper_footer_text)
                    or re.search(r"\b[A-Z]{2,}[A-Z0-9]*(?:[-/][A-Z0-9]+)+\b",
                                 upper_footer_text)
                )
                numeric_fragments = re.findall(r"\d+", upper_footer_text)
                has_combined_footer = has_footer_code and len(numeric_fragments) >= 2

                bottom_margin = max(45, page.rect.height * 0.08)
                in_bottom_margin = y >= page.rect.y1 - bottom_margin

                if in_bottom_margin and (page_number_pattern or has_combined_footer):
                    dbg(
                        f"p{page.number + 1} SKIP dynamic bottom footer |",
                        raw,
                        f"(y={y:.1f}, page_height={page.rect.height:.1f})",
                    )
                    continue

                if PERIOD_LINE_RE.search(raw):
                    dbg(f"p{page.number + 1} SKIP period line |", raw)
                    continue

                if is_repeated_header(tokens):
                    dbg(f"p{page.number + 1} SKIP repeated header |", raw)
                    continue

                if (
                    started
                    or header_found
                    or {"item", "volume", "rate"} <= set(tokens)
                ) and is_footer(tokens):
                    dbg(f"p{page.number + 1} BREAK footer (rest of page dropped) |", raw)
                    break

                # Integer amounts sirf asli table context mein.
                int_state["allow"] = bool(header_found or strict_seen)

                amount_lefts = [
                    bounds[column][0]
                    for column in ("Withdraw", "Deposit", "Balance")
                    if column in bounds
                ]
                amount_left = min(amount_lefts) if amount_lefts else None

                detected_date, date_indexes, date_in_column = extract_date_from_row(
                    row_words,
                    bounds.get("Date"),
                    amount_left,
                )

                record = build_record(row_words, date_indexes, bounds)

                # Header-less page par pehli asli row: Balance decimals wala ho to ye
                # transaction row hai, is liye integer debit/credit bhi accept karo.
                if not int_state["allow"] and AMOUNT_RE.fullmatch(
                    OD_RE.sub("", record["Balance"].replace(" ", ""))
                ):
                    int_state["allow"] = True
                    strict_seen = True
                    record = build_record(row_words, date_indexes, bounds)

                if detected_date:
                    record["Date"] = detected_date

                # Opening/Closing/Starting balance aur "Account Fees: $x" summary lines
                # transaction nahi. "Balance Forward" row KEEP hoti hai (output mein chahiye).
                # Inke baad wrap-chain bhi tod do taake agli line pichli row mein na chipke.
                if record["Description"].lower().startswith(
                    ("opening balance", "closing balance", "account fees",
                     "starting balance","irregularities found ")
                ):
                    dbg(f"p{page.number + 1} SKIP opening/closing/starting/fees |", raw)
                    last_record, last_y = None, None
                    continue

                # Period ending wali row poori skip.
                if "period ending" in record["Description"].lower():
                    last_record = None
                    continue

                has_transaction_amount = has_amount(record)

                # Wrapped-line safety: date Date column ke BAHAR mili, amount nahi hai
                # aur pichli row ke qareeb hai to ye continuation hai.
                looks_wrapped = (
                    started
                    and last_record is not None
                    and last_y is not None
                    and not has_transaction_amount
                    and 0 < (y - last_y) <= MAX_WRAP_GAP
                )
                if (
                    detected_date
                    and not date_in_column
                    and bounds.get("Date")
                    and looks_wrapped
                ):
                    record = build_record(row_words, set(), bounds)
                    detected_date = ""
                    has_transaction_amount = has_amount(record)

                has_date = bool(DATE_RE.fullmatch(record["Date"]))
                has_description = bool(record["Description"].strip())

                # Multi-line cell: date + description pehli line par, amount agli line par
                # (e.g. RBC "02 Jan e-Transfer ..." / "CA7HNhvD  5,602.27"). Pichli record
                # mein abhi amount nahi hai, aur ye line bina date ke amount layi hai to
                # naya transaction mat banao, usi record mein merge karo.
                if (
                    has_description
                    and has_transaction_amount
                    and not has_date
                    and started
                    and last_record is not None
                    and not has_amount(last_record)
                    and last_y is not None
                    and 0 < (y - last_y) <= MAX_WRAP_GAP
                ):
                    dbg(f"p{page.number + 1} MERGE amount line into previous row |", raw)
                    last_record["Description"] = (
                        last_record["Description"] + " " + record["Description"]
                    ).strip()
                    for column in ("Withdraw", "Deposit", "Balance"):
                        if record[column]:
                            last_record[column] = record[column]
                    last_y = y
                    continue

                # Naya multi-line cell jis ki PEHLI line mein na date hai na amount, jab ke
                # pichli record mukammal hai (amount wali) aur agli line sirf amount layi hai:
                # ye pichli record ka wrap nahi, naya transaction hai.
                starts_new_cell = False
                if (
                    has_description
                    and not has_date
                    and not has_transaction_amount
                    and started
                    and last_record is not None
                    and has_amount(last_record)
                    and li + 1 < len(page_lines)
                ):
                    nxt = page_lines[li + 1]
                    if 0 < nxt["y"] - y <= MAX_WRAP_GAP:
                        nrow = [
                            ((w[0] + w[2]) / 2, w[4], w[0], w[2])
                            for w in nxt["words"]
                        ]
                        ndate, _, _ = extract_date_from_row(
                            nrow, bounds.get("Date"), amount_left
                        )
                        if not ndate and has_amount(build_record(nrow, set(), bounds)):
                            starts_new_cell = True

                if has_description and (has_date or has_transaction_amount or starts_new_cell):
                    transactions.append(record)
                    started = True
                    last_record = record
                    last_y = y

                # Wrapped/continued description: first character ki checking nahi.
                elif (
                    started
                    and last_record is not None
                    and has_description
                    and not has_date
                    and not has_transaction_amount
                    and last_y is not None
                    and 0 < (y - last_y) <= MAX_WRAP_GAP
                ):
                    last_record["Description"] = (
                        last_record["Description"] + " " + record["Description"]
                    ).strip()
                    last_y = y

                else:
                    dbg(f"p{page.number + 1} IGNORED line (no date/amount, not a wrap) "
                        f"started={started} gap={None if last_y is None else round(y - last_y, 1)} |", raw)

    finally:
        doc.close()

    # ======================================================
    # DATAFRAME
    # ======================================================
    df = pd.DataFrame(transactions, columns=COLUMN_NAMES)

    if df.empty:
        return df
    # Remove Serial #: 648 Amount: $192.77 from Description
    df = df[
        ~df["Description"].str.contains(
            r"\bserial\s*#?\s*:?\s*\d*\s*amount\s*:?\s*\$?\s*[\d,]+(?:\.\d+)?",
            case=False, regex=True, na=False,
        )
    ].reset_index(drop=True)
    # ---------------- cleaning ----------------
    desc_lower = df["Description"].str.strip().str.lower()
    date_empty = df["Date"].str.strip().eq("")

    def amount_series_ok(series):
        """Amount column ko validate karo (spaces aur TD 'OD' suffix hata kar)."""
        return (
            series
            .astype(str)
            .str.replace(" ", "", regex=False)
            .str.replace(r"(?i)(?<=\d)OD$", "", regex=True)
            .str.fullmatch(ANY_AMOUNT_RE)
            .fillna(False)
        )

    amount_mask = pd.Series(False, index=df.index)
    for column in ("Withdraw", "Deposit", "Balance"):
        amount_mask |= amount_series_ok(df[column])

    drop_mask = desc_lower.str.startswith("closing") | (
        date_empty
        & desc_lower.str.contains("cheque", regex=False)
        & ~amount_mask
    )
    if debug and drop_mask.any():
        dbg("DROPPED by closing/cheque filter:\n", df.loc[drop_mask].to_string())
    df = df.loc[~drop_mask].reset_index(drop=True)

    # ---------------- dates ----------------
    # NOTE: yahan lru_cache NAHI hai. Year-less dates ("02 Jan") har saal repeat hoti hain,
    # cache se 2025 ki date 2024 ban jati thi aur year-state update nahi hota tha.
    def fmt(text):
        if pd.isna(text):
            return ""

        text = normalize_date_candidate(text)
        if not text:
            return ""

        if DATE_RE.fullmatch(text):
            try:
                parsed = parse_statement_date(text)
                if not pd.isna(parsed):
                    return parsed.strftime("%d/%m/%Y")
            except (KeyError, ValueError, TypeError, IndexError):
                pass

        return text        # format na ban sake to scanned ki exact value

    df["Date"] = df["Date"].map(fmt)

    # Sirf wo rows jinki description "closing" se shuru ho (OCR variants ke sath).
    closing_mask = df["Description"].str.lower().str.contains(
        r"^\s*(?:closing|cosing|dosing)\b", regex=True, na=False
    )
    if debug and closing_mask.any():
        dbg("DROPPED by 'closing|cosing|dosing' filter:\n", df.loc[closing_mask].to_string())
    df = df[~closing_mask].reset_index(drop=True)

    amount_columns = ["Withdraw", "Deposit", "Balance"]
    valid_amount_mask = df[amount_columns].apply(amount_series_ok).any(axis=1)

    if debug and (~valid_amount_mask).any():
        dbg("DROPPED because no valid amount (AMOUNT_RE):\n", df.loc[~valid_amount_mask].to_string())
    df = df.loc[valid_amount_mask].reset_index(drop=True)

    # TD overdraft balance: "1,091.86OD" -> "-1,091.86"
    df["Balance"] = df["Balance"].astype(str).str.replace(
        r"(?i)^\s*\$?([\d,]+(?:\.\d+)?)\s*OD$", r"-\1", regex=True
    )

    if fill_dates:
        df["Date"] = df["Date"].replace("", pd.NA).ffill().fillna("")

    return df


ocr = RapidOCR()
CARD_TYPE_KEYWORDS = ("mastercard", "visa", "card","visaj")
def check_td_bank(pdf_path):

    with pymupdf.open(pdf_path) as pdf:

        if len(pdf) == 0:
            return extract_bank_statement(pdf_path)

        page = pdf[0]

        pix = page.get_pixmap(
            matrix=pymupdf.Matrix(2, 2),
            alpha=False
        )

        img_bytes = pix.tobytes("png")

        # OCR
        result, _ = ocr(img_bytes)

        if not result:

            return extract_bank_statement(pdf_path)

        # Get OCR elements
        elements = []

        for item in result:

            text = str(item[1]).strip()

            if text:
                elements.append(text)

        if not elements:
            return extract_bank_statement(pdf_path)

        # First 3 + last 3 elements
        check_elements = elements[:3] + elements[-3:]

        # =================================================
        # TD IDENTIFICATION
        # =================================================

        # Check individual elements
        for text in check_elements:

            text = text.upper().strip()

            text = re.sub(r"[\s\-]+", " ", text)

            if re.search(r"\bTD\s+BANK\b", text):
                return TD_bank(pdf_path)

            if re.search(r"\bTD\s+BUSINESS\b", text):
                return TD_bank(pdf_path)

            # Incomplete OCR reading: TD B...
            if re.match(r"^TD\s+B", text):
                return TD_bank(pdf_path)

        # =================================================
        # CHECK COMBINED ELEMENTS
        # =================================================

        combined_text = " ".join(check_elements).upper()

        combined_text = re.sub(
            r"[\s\-]+",
            " ",
            combined_text
        )

        if re.search(r"\bTD\s+BANK\b", combined_text):
            return TD_bank(pdf_path)

        if re.search(r"\bTD\s+BUSINESS\b", combined_text):
            return TD_bank(pdf_path)

        # TD and B split into separate OCR elements
        if re.search(r"\bTD\s+B", combined_text):
            return TD_bank(pdf_path)

        return extract_bank_statement(pdf_path)

def identify_pdf_type(pdf_path):

    with pymupdf.open(pdf_path) as pdf:

        if len(pdf) == 0:
            return extract_bank_statement(pdf_path)

        page = pdf[0]

        # Header region: first 20%
        header_rect = pymupdf.Rect(
            0,
            0,
            page.rect.width,
            page.rect.height * 0.20
        )

        header_text = page.get_text(
            clip=header_rect
        ).strip().lower()


        if any(
            re.search(
                r"\b" + re.escape(word) + r"\b",
                header_text
            )
            for word in CARD_TYPE_KEYWORDS
        ):
            return CC_extract_credit_card(pdf_path)

    # TD BANK IDENTIFICATION USING RAPIDOCR
    return check_td_bank(pdf_path)