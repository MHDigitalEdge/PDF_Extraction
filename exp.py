import os
import re
import difflib
from collections import Counter

import numpy as np
import pandas as pd
import pymupdf  # PyMuPDF

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_DATE = re.compile(r"^\s*(\S{1,4}?)[\W_]*(?=[OoIl]*[0-9])([0-9OoIl]{1,2})[\W_]*[A-Za-z]?[\W_]*(20[0-9OoIl]{2})\s*(.*)$")
_HDR = re.compile(r"balanceas|availablebal|balanceasof|availablebalance|currentlyviewing|tdbusiness|includesavailable"
                  r"|notanofficial|copyright|fineprint|securityinformation|accountactivity|asofjul")
_KNOWN = ["OPEN ACCOUNT", "MONTHLY PLAN FEE", "SERVICE CHARGE", "OVERDRAFT INTEREST",
          "BUS LINE FEE", "CASH WITHDRAWAL", "SEND E-TFR FEE", "REVERSE E-TFR FEE"]

_ocr = None


def _get_ocr():
    """rapidocr_onnxruntime 1.2.3: constructor ko kuch pass NAHI karna (det_* kwargs se KeyError aata hai).
    Thresholds call-time par jaate hain (_run_ocr)."""
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def _run_ocr(ocr, img3):
    res, _ = ocr(img3, text_score=0.3, box_thresh=0.4, unclip_ratio=1.6)
    return res


def _prep(img):
    """scan has grey highlight bands + texture: blur + Otsu binarisation makes 1.2.3's recogniser far more accurate"""
    import cv2
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def _read_boxes(pdf_path, zoom=3):
    ocr, pages = _get_ocr(), []
    with pymupdf.open(pdf_path) as doc:
        for pn, page in enumerate(doc):
            pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w)
            if (img < 140).mean() < 0.0006:
                pages.append((pn, pix.w, pix.h, []))
                continue
            res = _run_ocr(ocr, np.ascontiguousarray(np.stack([_prep(img)] * 3, -1)))
            items = []
            for box, text, sc in (res or []):
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                items.append((min(xs), max(xs), min(ys), max(ys), text, float(sc)))
            pages.append((pn, pix.w, pix.h, items))
            #print(f"[TD_bank] OCR page {pn + 1}/{len(doc)}", flush=True)
    return pages


def _lines(items):
    if not items:
        return []
    tol = 0.4 * float(np.median([it[3] - it[2] for it in items]))
    items = sorted(items, key=lambda t: (t[2] + t[3]) / 2)
    groups = [[items[0]]]
    for it in items[1:]:
        gcy = np.mean([(a[2] + a[3]) / 2 for a in groups[-1]])
        if abs((it[2] + it[3]) / 2 - gcy) <= tol:
            groups[-1].append(it)
        else:
            groups.append([it])
    out = []
    for g in groups:
        g.sort(key=lambda t: t[0])
        text, spans = "", []
        for it in g:
            text += " " if text else ""
            spans.append((len(text), len(text) + len(it[4]), it[0], it[1]))
            text += it[4]
        out.append((text, spans, (min(a[2] for a in g), max(a[3] for a in g))))
    return out


def _redge(spans, end, W):
    for s, e, x0, x1 in spans:
        if s <= end - 1 < e:
            return (x0 + (min(end, e) - s) / max(e - s, 1) * (x1 - x0)) / W
    return spans[-1][3] / W


def _try_date(y, mo, d):
    try:
        return pd.Timestamp(y, mo, d)
    except ValueError:
        return None


def _mk_date(m, prev=None):
    """OCR'd 'OC1 06, 2025' / 'D6C 12' / 'F@b 17' -> Timestamp.  Dates only move forward, so the previous
    row's date is used to disambiguate / repair a garbled month."""
    fix = str.maketrans("OoIl", "0011")
    try:
        year, day = int(m.group(3).translate(fix)), int(m.group(2).translate(fix))
    except ValueError:
        return prev
    tok = m.group(1).lower().translate(str.maketrans({"0": "o", "1": "t", "@": "a", "6": "e", "8": "e",
                                                       "5": "s", "/": "l"}))
    tok = re.sub(r"[^a-z]", "", tok)
    cands = []
    for mo in (difflib.get_close_matches(tok, _MONTHS, n=3, cutoff=0.5) if tok else []):
        d = _try_date(year, _MONTHS.index(mo) + 1, day)
        if d is not None:
            cands.append(d)
    if prev is None:
        return cands[0] if cands else None
    ok = [d for d in cands if d >= prev and (d - prev).days <= 45]
    if ok:
        return min(ok)
    if any((d.year, d.month) == (prev.year, prev.month) for d in cands):
        return prev                                     # day misread inside the same month
    for off in (0, 1):                                  # month unreadable: same month, else next month
        y, mth = prev.year, prev.month + off
        if mth > 12:
            y, mth = y + 1, 1
        d = _try_date(y, mth, day)
        if d is not None and d >= prev and (d - prev).days <= 45:
            return d
    return prev


_STATIC_VOCAB = ["SEND E-TFR FEE", "MOBILE DEPOSIT", "AMEX BILL PYMT MSP", "TD VISA24296517", "TD MC 24296517",
                 "TD AXP 24296517", "TD VISA PREAUTH PYMT", "MH ENTERPRISE MSP", "RALLY BUS CA, I MSP",
                 "COSTCO WHOLESAL", "TD VISA24296517 BPAD", "E-TFR ****** AP", "OPEN ACCOUNT", "MONTHLY PLAN FEE",
                 "SERVICE CHARGE", "OVERDRAFT INTEREST", "BUS LINE FEE", "CASH WITHDRAWAL", "REVERSE E-TFR FEE",
                 "RECLAIM E-TFR ***B7U", "Milton Youth So MSP", "Simon Pure Mark MSP", "Weston Frontlin MSP",
                 "Project Hostel MSP", "SEIU LOCAL 1 CA AP", "INCORP SYNOD AP", "The LIFE AP",
                 "WSIB,SIMCOE PLA AP", "R.F.MOTE LTD723 BPY", "Applegrove CC P CAP", "ENERCARE HS Q4W4A3",
                 "DOMINOS PIZZA #", "MTO TSD SO BOWM", "GC 1175-DEPOSIT", "TD ATM W/D 003109",
                 "CBSA CUSTOMS W8K4J3", "CICS MSP", "VISA CB24296517 MSP", "Central Station BPY"]


def _key(x):
    return re.sub(r"[^a-z0-9*]", "", x.lower())


def _snap(d, vocab):
    """snap a description to a known one when it differs only by OCR noise"""
    k = _key(d)
    if "***" in d or "TFR-" in d or not k:
        return d
    keys = {_key(v): v for v in vocab}
    if k in keys:
        return keys[k]
    best = difflib.get_close_matches(k, list(keys), n=1, cutoff=0.84)
    if best and abs(len(best[0]) - len(k)) <= 2:
        return keys[best[0]]
    return d


def _clean_desc(d):
    d = re.sub(r"[^\x20-\x7e]", " ", d)                          # stray non-ASCII junk
    d = re.sub(r"(?<=[A-Za-z0-9])[:;](?=[A-Za-z0-9*#])", " ", d)          # stray ':' ';' between words
    if "*" in d:
        d = d.replace("$", "s")
    d = re.sub(r"(?<=\d)@(?=\d)", "Q", d)
    d = re.sub(r"(?<=[A-Z])@(?=[A-Z])", "O", d)
    d = re.sub(r"\s+", " ", d).strip(" .,;:|_-'`")
    squashed = re.sub(r"[^A-Z]", "", d.upper())
    for k in _KNOWN:                                    # MONTHLYPLANFEE -> MONTHLY PLAN FEE
        if squashed.startswith(re.sub(r"[^A-Z]", "", k)):
            return k
    d = re.sub(r"^VV", "W", d)                          # VVH240 -> WH240
    d = re.sub(r"W[1lIi]RE", "WIRE", d)
    d = re.sub(r"(\d{6}S\d+)\s*W[1lIi]?RE.*", r"\1WIRE", d)
    # SEND E-TFR ***abc   (OCR variants: SEND.E-TFR, SEND E2 TFR, **abc, trailing junk from the amount)
    m = re.match(r"^S?END\W*E\W{0,2}\d?\W{0,2}T\w?R[^*]{0,3}\*+\s*([A-Za-z0-9]{3})", d, re.I) or \
        re.match(r"^S?END\W*E\W{0,2}\d?\W{0,2}T\w?R\W{0,2}[*+#$]*\s*([A-Za-z0-9]{3})$", d, re.I)
    if m:
        return f"SEND E-TFR ***{m.group(1)}"
    m = re.match(r"^(?:R\wGRS ?BNK ?M\w|CIBC ?(MC|VISA))\W*([A-Za-z0-9]{6})$", d, re.I)
    if m:
        ref = m.group(2).upper()
        ref = "".join(c.translate(str.maketrans("0125869", "OIZSBGG")) if i % 2 == 0 else
                      c.translate(str.maketrans("OIZSBGQ", "0125860")) for i, c in enumerate(ref))
        pre = "ROGRS BNK MC" if d.upper().startswith("R") else f"CIBC {m.group(1).upper()}"
        return f"{pre} {ref}"
    if re.match(r"^RAL+Y ?BUS.*MSP$", d):
        return "RALLY BUS CA, I MSP"
    m = re.match(r"^E\W{0,2}TRANSFER\W{0,2}\*+\s*([A-Za-z0-9]{3})", d, re.I)
    if m:
        return f"E-TRANSFER ***{m.group(1)}"
    m = re.match(r"^(CANCEL|RECLAIM) E\W{0,2}TFR\W{0,2}\*+\s*([A-Za-z0-9]{3})", d, re.I)
    if m:
        return f"{m.group(1).upper()} E-TFR ***{m.group(2)}"
    m = re.match(r"^E\W{0,2}TFR\W{0,2}\*+\s*([A-Za-z0-9]{2})\W*\*+\s*([A-Za-z]{3})", d, re.I)
    if m:
        return f"E-TFR ***{m.group(1)}***{m.group(2).upper()}"
    d = d.replace("E--TFR", "E-TFR").replace("SEND-E-TFR", "SEND E-TFR")
    d = re.sub(r"(?<=[A-Z])0(?=[A-Z])", "O", d)
    d = re.sub(r"(?<=[A-Z])l(?=[A-Z])", "I", d)
    m = re.match(r"^TDMS ?S ?TMT\W{0,2}([A-Za-z]{3})\W?BUS$", d, re.I)
    if m:
        return f"TDMS STMT {m.group(1).upper()} BUS"
    d = re.sub(r"(?<=[A-Z])MSP$", " MSP", d)
    m = re.match(r"^([A-Z0-9]{2})([A-Z0-9]{3})\s*[.]?T[FER]R[-\s.]*(T[O0]|FR)\s*(.*)$", d)
    if m:                                               # code = 2 letters + 3 digits
        a = m.group(1).translate(str.maketrans("10584", "IOSBA"))
        b = m.group(2).translate(str.maketrans("OIlSBZ", "011582"))
        rest = m.group(4).strip(" .,")
        digits = re.sub(r"\D", "", rest)
        if len(digits) >= 6:                            # account number 7303504
            rest = digits
        elif m.group(3).startswith("T"):
            rest = "C/C"
        elif not digits:
            rest = "C/C"
        return f"{a}{b} TFR-{m.group(3).replace('0', 'O')} {rest}".strip()
    return _snap(d, _STATIC_VOCAB)


_TOK = re.compile(r"(?<![A-Za-z*])[(\-]*[$S]?\s?[(\-]*\d[\d,.:]*\)?")
_NUM_ZONE = 0.58


def _similar(b, v):
    s1, s2 = str(int(round(b * 100))), str(int(round(abs(v) * 100)))
    return (s1 != s2 and (s2.endswith(s1) or s1.endswith(s2))) or \
        difflib.SequenceMatcher(None, s1, s2).ratio() >= 0.75


def _parse(pages, paren_negative=True):
    rows, prev_date = [], None
    for pn, W, H, items in pages:
        plines = _lines(items)
        first = next((q for q, (tx, _, _y) in enumerate(plines)
                      if _DATE.match(tx) and _mk_date(_DATE.match(tx), prev_date) is not None), None)
        if first is None:                               # blank / footer / header-only page
            continue
        for text, spans, yy in plines[first:]:              # everything above the first dated line is page header
            if _HDR.search(re.sub(r"\s+", "", text).lower()):
                continue
            m, off = _DATE.match(text), 0
            date = _mk_date(m, prev_date) if m else None
            if date is not None:
                off = m.start(4)
            else:                                       # date not read: borrow the previous one if the
                nums = [t for t in _TOK.finditer(text) if _redge(spans, t.end(), W) >= _NUM_ZONE]
                if prev_date is None or len(nums) < 2:  # line still looks like a transaction
                    continue
                date = prev_date
                if re.match(r"(balance|available|total)", re.sub(r"\W", "", text).lower()):
                    continue
            prev_date = date
            toks = []
            for t in _TOK.finditer(text, off):
                red = _redge(spans, t.end(), W)
                if red >= _NUM_ZONE:
                    raw = t.group()
                    toks.append(dict(start=t.start(), end=t.end(), raw=raw, digits=re.sub(r"\D", "", raw),
                                     red=red, paren=("(" in raw or ")" in raw),
                                     minus=("-" in raw and "(" not in raw and ")" not in raw)))
            k = 0
            while k < len(toks) - 1:
                t0, t1 = toks[k], toks[k + 1]
                if (re.match(r"^[(\-]*[$S]", t0["raw"]) and not re.search(r"[.,:]\d{2}\)?$", t0["raw"])
                        and t1["start"] - t0["end"] <= 2):
                    t1.update(start=t0["start"], digits=t0["digits"] + t1["digits"],
                              paren=t0["paren"] or t1["paren"], minus=t0["minus"] or t1["minus"])
                    del toks[k]
                else:
                    k += 1
            desc = text[off: toks[0]["start"]] if toks else text[off:]
            rows.append(dict(page=pn, date=date, desc=_clean_desc(desc), toks=toks, y=yy, W=W, H=H))

    reds = np.array([t["red"] for r in rows for t in r["toks"]])
    cen = np.array([0.69, 0.80, 0.92])
    if reds.size >= 3:
        for _ in range(25):
            lab = np.abs(reds[:, None] - cen[None]).argmin(1)
            new = np.array([np.median(reds[lab == k]) if (lab == k).any() else cen[k] for k in range(3)])
            if np.allclose(new, cen, atol=1e-4):
                break
            cen = new
    cen = np.sort(cen)
    #print("[TD_bank] column centres:", np.round(cen, 3))

    for r in rows:
        cols = {0: [], 1: [], 2: []}
        for t in r["toks"]:
            cols[int(np.abs(t["red"] - cen).argmin())].append(t)

        def cell(ts):
            if not ts or not "".join(t["digits"] for t in ts):
                return None
            return dict(v=int("".join(t["digits"] for t in ts)) / 100.0,
                        paren=any(t["paren"] for t in ts), minus=any(t["minus"] for t in ts))
        d, c, b = cell(cols[0]), cell(cols[1]), cell(cols[2])
        r["bal"] = b
        r["amt"], r["pos"] = (d, -1) if d else ((c, 1) if c else (None, None))
        if d and c:
            r["amt"], r["pos"] = (d, -1) if d["v"] >= c["v"] else (c, 1)

    chain = [i for i, r in enumerate(rows) if r["bal"] is not None or r["amt"] is not None]
    while chain and rows[chain[0]]["bal"] is None:
        chain.pop(0)
    n, INF, BAD = len(chain), 1e9, 8.0
    info = {}
    if n:
        cost = np.full((n, 3), INF)
        val = np.zeros((n, 3))
        back = np.zeros((n, 3), dtype=int)
        how = [[None] * 3 for _ in range(n)]
        r0 = rows[chain[0]]
        for k in (0, 1):
            s = (1, -1)[k]
            cost[0, k] = 0.0 if ((s < 0) == (r0["bal"]["paren"] or r0["bal"]["minus"])) else 0.6
            val[0, k] = s * r0["bal"]["v"]
            how[0][k] = ("first", r0["pos"], r0["amt"]["v"] if r0["amt"] else None)
        for j in range(1, n):
            r = rows[chain[j]]
            a, p, b = (r["amt"]["v"] if r["amt"] else None), r["pos"], (r["bal"]["v"] if r["bal"] else None)
            for k in range(3):
                best = (INF, 0, None, 0.0)
                for kp in range(3):
                    if cost[j - 1, kp] >= INF:
                        continue
                    vp = val[j - 1, kp]
                    if k < 2:
                        if b is None:
                            continue
                        s = (1, -1)[k]
                        vc = s * b
                        em = 0.0 if ((s < 0) == (r["bal"]["paren"] or r["bal"]["minus"])) else 0.6
                        delta = vc - vp
                        if a is None:
                            tc, ty, d, am = 0.5, "inf", (1 if delta > 0 else -1), abs(delta)
                        else:
                            tc, ty, d, am = BAD, "bad", p, a
                            for dd in (1, -1):
                                if abs(delta - dd * a) < 0.015:
                                    tc, ty, d, am = (0.3 if (p is not None and dd != p) else 0.0), "ok", dd, a
                                    vc = vp + dd * a            # exact (OCR may be 1 cent off: 13641.50 vs .51)
                                    break
                            if ty == "bad":
                                dsg = 1 if delta > 0 else -1
                                rc = 2.5 if (p is None or dsg == p) else 6.5
                                if abs(delta) > 0.0 and rc < BAD:
                                    tc, ty, d, am = rc, "rep", dsg, abs(delta)
                        tot = cost[j - 1, kp] + tc + em
                    else:
                        if a is None or p is None:
                            continue
                        vc = vp + p * a
                        if b is not None and not _similar(b, vc):
                            continue
                        tot = cost[j - 1, kp] + (2.0 if b is not None else 0.4)
                        ty, d, am = "der", p, a
                    if tot < best[0]:
                        best = (tot, kp, (ty, d, am), vc)
                cost[j, k], back[j, k], how[j][k], val[j, k] = best[0], best[1], best[2], best[3]
        k = int(np.argmin(cost[-1]))
        for j in range(n - 1, -1, -1):
            i = chain[j]
            ty, d, am = how[j][k]
            info[i] = dict(true=val[j, k], type=ty, dir=d, amt=am)
            k = back[j, k]

    out, bad, fixed = [], [], []
    for i, r in enumerate(rows):
        inf = info.get(i)
        if inf:
            amt_v, d, true = inf["amt"], inf["dir"], inf["true"]
        else:
            amt_v = r["amt"]["v"] if r["amt"] else None
            d, true = r["pos"], None
        debit = amt_v if (amt_v is not None and d == -1) else None
        credit = amt_v if (amt_v is not None and d == 1) else None
        if amt_v is not None and d is None:
            hint = any(k_ in r["desc"] for k_ in ("TFR-TO", "FEE", "CHARGE", "WITHDRA", "INTEREST",
                                                    "SEND", "PYMT", "STMT", "PREAUTH"))
            debit, credit = (amt_v, None) if hint else (None, amt_v)
        if true is None:
            bal = r["bal"]["v"] if r["bal"] else np.nan
        elif paren_negative:
            bal = true
        else:
            bal = (-abs(true) if (r["bal"] and r["bal"]["minus"] and (inf["type"] == "bad" or true < 0))
                   else abs(true))
        if not inf or inf["type"] in ("bad",):
            bad.append(i)
        elif inf["type"] in ("rep", "inf", "der"):
            fixed.append(i)
        out.append([r["date"], r["desc"], debit, credit, bal])
    df = pd.DataFrame(out, columns=["Date", "Description", "Debit", "Credit", "Balance"])
    df.attrs["unverified_rows"], df.attrs["repaired_rows"] = bad, fixed
    df.attrs["row_meta"] = [(r["page"], r["y"][0], r["y"][1], r["W"], r["H"]) for r in rows]
    return df


def _fix_accounts(df):
    """transfer rows carry an account number: repair OCR slips using the most common ones"""
    acc = df["Description"].str.extract(r"TFR-(?:TO|FR) (\d{5,})$")[0].dropna()
    common = [a for a, c in Counter(acc).most_common(4) if c >= 3]

    def fix(s_):
        m = re.search(r"(TFR-(?:TO|FR)) (\d{5,})$", s_)
        if not m or m.group(2) in common:
            return s_
        best = difflib.get_close_matches(m.group(2), common, n=1, cutoff=0.7)
        return s_[: m.start(2)] + best[0] if best else s_
    if common:
        df["Description"] = df["Description"].map(fix)

    vocab = list(_STATIC_VOCAB) + [v for v, c in Counter(df["Description"]).items()
                                   if c >= 2 and "*" not in v and "TFR-" not in v]
    df["Description"] = df["Description"].map(lambda x: _snap(x, vocab))
    return df


_VALID = [r"^SEND E-TFR FEE$", r"^SEND E-TFR \*\*\*\w{3}$", r"^E-TRANSFER \*\*\*\w{3}$",
          r"^(CANCEL|RECLAIM) E-TFR \*\*\*\w{3}$", r"^E-TFR \*\*\*\w{2}\*\*\*[A-Z]{3}$", r"^E-TFR \*+ AP$",
          r"^[A-Z]{2}\d{3} TFR-(TO|FR) (C/C|\d{7})$", r"^TDMS STMT [A-Z]{3} BUS$", r"^\d{6}S\d+WIRE$"]


def _valid(d, vocab):
    return d in vocab or any(re.match(p, d) for p in _VALID)


def _from_crop(boxes):
    """OCR boxes of a one-line crop (description zone) -> description string"""
    J = re.sub(r"^\W*\d{1,3}\s+", "", " ".join(boxes))            # tail of the year ('25 ', '125 ')
    if re.search(r"TRANSFER", J, re.I):
        kind, pat = "E-TRANSFER", r"TRANSFER"
    elif re.search(r"S?END", J, re.I) and re.search(r"E\W{0,2}T\w?R", J, re.I):
        kind, pat = "SEND E-TFR", r"E\W{0,2}T\w?R"
    else:
        return _clean_desc(J)
    for k in range(len(boxes) - 1, -1, -1):
        mm = re.search(pat, boxes[k], re.I)
        if mm:                                          # the 3-char code is in this box or in the next one
            code = re.sub(r"[^A-Za-z0-9]", "", boxes[k][mm.end():])
            if not code and k + 1 < len(boxes):
                code = re.sub(r"[^A-Za-z0-9]", "", boxes[k + 1])
            return f"{kind} ***{code}" if len(code) == 3 else _clean_desc(J)
    return _clean_desc(J)


def _refine_descriptions(df, pdf_path, scales=(2, 3, 2.5)):
    """2nd pass: weak descriptions (random 3-char e-transfer codes, ref numbers...) are re-OCR'd from a tight
    crop of just that line at the scan's native resolution. A new reading is accepted only if it looks valid."""
    meta = df.attrs.get("row_meta")
    if not meta or not pdf_path or not os.path.exists(pdf_path):
        return df
    cnt = Counter(df["Description"])
    vocab = set(_STATIC_VOCAB) | {v for v, c in cnt.items() if c >= 3}
    todo = [i for i, d in enumerate(df["Description"]) if not _valid(d, vocab)]
    if not todo:
        return df
    ocr, changed = _get_ocr(), 0
    with pymupdf.open(pdf_path) as doc:
        for i in todo:
            pn, y0, y1, W, H = meta[i]
            pg = doc[pn]
            z = W / pg.rect.width
            pad = 0.35 * (y1 - y0)
            clip = pymupdf.Rect(0.18 * pg.rect.width, max((y0 - pad) / z, 0), 0.60 * pg.rect.width,
                                min((y1 + pad) / z, pg.rect.height))
            for sc in scales:
                pix = pg.get_pixmap(matrix=pymupdf.Matrix(sc, sc), clip=clip, colorspace=pymupdf.csGRAY)
                img = _prep(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w).copy())
                img = np.pad(img, ((16, 16), (16, 16)), constant_values=255)
                try:
                    res = _run_ocr(ocr, np.ascontiguousarray(np.stack([img] * 3, -1)))
                except Exception:
                    res = None
                if not res:
                    continue
                res = sorted(res, key=lambda r: min(p[0] for p in r[0]))
                new = _snap(_from_crop([r[1] for r in res]), vocab)
                if _valid(new, vocab):
                    if new != df.at[i, "Description"]:
                        changed += 1
                    df.at[i, "Description"] = new
                    break
    #print(f"[TD_bank] description re-OCR: {len(todo)} weak lines tried, {changed} changed")
    return df

def TD_bank(pdf_path):
    """
    TD Account Activity PDF -> DataFrame[
        Date, Description, Debit, Credit, Balance
    ]

    No PKL cache.
hashlib    Every request performs fresh OCR processing.
    """

    zoom = 3

    # Har execution par fresh OCR
    pages = _read_boxes(pdf_path, zoom)

    df = _fix_accounts(_parse(pages, paren_negative=False))
    df = _fix_accounts(_refine_descriptions(df, pdf_path))

    bad = df.attrs.get("unverified_rows", [])
    fixed = df.attrs.get("repaired_rows", [])

    cnt = Counter(df["Description"])

    odd = [
        i for i, d in enumerate(df["Description"])
        if cnt[d] < 2 and not any(re.match(p, d) for p in _VALID)
    ]

    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%d/%m/%y")

    num = ["Debit", "Credit"]
    df[num] = df[num].round(2).astype(object).where(
        df[num].notna(), ""
    )

    df["Balance"] = pd.to_numeric(
        df["Balance"], errors="coerce"
    ).round(2)

    df.attrs.update(
        unverified_rows=bad,
        repaired_rows=fixed,
        check_descriptions=odd
    )

    # print(
    #     f"[TD_bank] {len(df)} rows | "
    #     f"{len(fixed)} repaired from the running balance | "
    #     f"{len(bad)} unreconciled | "
    #     f"{len(odd)} descriptions to eyeball "
    #     f"(df.attrs['check_descriptions'])"
    # )

    return df

