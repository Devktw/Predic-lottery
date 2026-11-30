"""โหลดผลหวยดิบ + สร้าง feature ดวงดาว"""
import math, os
import ephem
import numpy as np
import pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PLANETS = ["Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn"]


def load_draws() -> pd.DataFrame:
    rows = []
    for f in sorted(os.listdir(RAW)):
        r = {"date": f[:-4]}
        for line in open(os.path.join(RAW, f)).read().splitlines()[1:]:
            p = line.split()
            if not p:
                continue
            if p[0] in ("FIRST", "TWO"):
                r[p[0].lower()] = p[1]
            elif p[0] == "THREE_LAST":
                r["three_last"] = p[1]
        rows.append(r)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["first", "two"]).reset_index(drop=True)
    df["tens"] = df["two"].str[0].astype(int)
    df["units"] = df["two"].str[1].astype(int)
    return df


def astro_features(dates) -> np.ndarray:
    """ตำแหน่งดาว (ecliptic longitude) ณ 16:30 เวลาไทย (09:30 UTC) แปลงเป็น sin/cos + ระยะห่างจันทร์-อาทิตย์"""
    out = []
    for d in dates:
        obs = ephem.Date(d.strftime("%Y/%m/%d") + " 09:30")
        f, lon = [], {}
        for name in PLANETS:
            b = getattr(ephem, name)(obs)
            l = float(ephem.Ecliptic(b).lon)
            lon[name] = l
            f += [math.sin(l), math.cos(l)]
        elong = (lon["Moon"] - lon["Sun"]) % (2 * math.pi)  # ข้างขึ้นข้างแรม
        f += [math.sin(elong), math.cos(elong), d.day / 31, d.weekday() / 6]
        out.append(f)
    return np.array(out, dtype=np.float32)
