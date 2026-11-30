"""แปลง dataset คนดังไทย (Wikidata) เป็นแผนที่ "เลขที่คนตี" ต่อแต่ละงวด (100 ช่อง 00-99)"""
import datetime as dt, math, os
import numpy as np, pandas as pd

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "celebs_th.csv")
WIN = 3  # นับคนที่วันเกิด (หรือวันเสียชีวิต) ห่างวันออกรางวัลไม่เกิน WIN วัน


def load_celebs():
    c = pd.read_csv(CSV)
    c = c[c.prec == 11].copy()                                   # เอาเฉพาะที่รู้วันเกิดครบ
    for col in ("dob", "dod"):
        c[col] = pd.to_datetime(c[col], errors="coerce", utc=True).dt.tz_localize(None)
    c["w"] = np.log1p(c["sl"])                                   # ความดัง
    return c.dropna(subset=["dob"]).reset_index(drop=True)


def _nums(day, month, year_ce, draw_year):
    """เลขที่คนมักตีจากวันสำคัญของคนนั้น: วัน/เดือน/ปี พ.ศ./อายุ/ผลรวม + กลับเลข"""
    be = year_ce + 543
    base = {day, month, be, draw_year - year_ce, (draw_year - year_ce) - 1, day + month, day + month + be % 100}
    s = {f"{n % 100:02d}" for n in base}
    return s | {x[::-1] for x in s}


def celeb_maps(dates, celebs=None):
    """คืน (n,100) น้ำหนักรวมของแต่ละเลข ต่อแต่ละงวด"""
    c = celebs if celebs is not None else load_celebs()
    ev = []                                                      # เหตุการณ์: (เดือน, วัน, ปีของเหตุการณ์, น้ำหนัก)
    for r in c.itertuples():
        ev.append((r.dob.month, r.dob.day, r.dob.year, r.w))
        if pd.notna(r.dod):
            ev.append((r.dod.month, r.dod.day, r.dod.year, r.w * 0.5))   # วันสิ้นชีพให้น้ำหนักครึ่งเดียว
    S = np.zeros((len(dates), 100), dtype=np.float32)
    by_md = {}
    for m, d, y, w in ev:
        by_md.setdefault((m, d), []).append((y, w))
    for i, D in enumerate(pd.to_datetime(list(dates))):
        for off in range(-WIN, WIN + 1):
            t = D + pd.Timedelta(days=off)
            for y, w in by_md.get((t.month, t.day), []):
                if y >= D.year:                                  # ยังไม่เกิด/ยังไม่เกิดเหตุ ณ ตอนนั้น
                    continue
                wt = w / (1 + abs(off))
                for n in _nums(t.day, t.month, y, D.year):
                    S[i, int(n)] += wt
    return S


def digit_feats(S):
    """รวม 100 ช่องเป็นน้ำหนักต่อหลักสิบ (10) และหลักหน่วย (10) + รวมรวม"""
    P = S.reshape(len(S), 10, 10)
    tot = S.sum(1, keepdims=True) + 1e-6
    return np.hstack([P.sum(2) / tot, P.sum(1) / tot, np.log1p(tot)]).astype(np.float32)
