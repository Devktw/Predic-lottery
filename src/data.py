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


def _elong(d) -> float:
    obs = ephem.Date(d.strftime("%Y/%m/%d") + " 09:30")
    s, m = ephem.Sun(obs), ephem.Moon(obs)
    return (float(ephem.Ecliptic(m).lon) - float(ephem.Ecliptic(s).lon)) % (2 * math.pi)


def belief_features(dates) -> np.ndarray:
    """ความเชื่อแบบไทยๆ: ค่ำ/วันพระ/วันเกิด(วันในสัปดาห์)/ปีนักษัตร/เลขมงคลของวันที่ออก"""
    out = []
    for d in dates:
        tithi = int(_elong(d) / (2 * math.pi) * 30)            # 0-29 ประมาณขึ้น/แรมกี่ค่ำ
        waxing = tithi < 15
        kham = tithi % 15 + 1                                    # ค่ำที่ 1-15
        wan_phra = 1.0 if kham in (8, 15) else 0.0              # วันพระ (ขึ้น/แรม 8 ค่ำ, 15 ค่ำ)
        full_moon = 1.0 if tithi in (14, 15) else 0.0           # วันเพ็ญ
        be = d.year + 543                                        # พ.ศ.
        zodiac = (be - 4) % 12                                   # ปีนักษัตร 0=ชวด..11=กุน
        wd = np.zeros(7); wd[d.weekday()] = 1                    # วันเกิด/สีประจำวัน
        zd = np.zeros(12); zd[zodiac] = 1
        lucky = [d.day % 10 == 9, d.day % 10 == 8, d.day == 16, d.month in (8, 9),
                 (d.day + d.month) % 9 == 0, be % 10 == 9]      # เลข 9/8 เลขมงคล
        out.append([kham / 15, float(waxing), wan_phra, full_moon, d.day % 10 / 9, d.month / 12,
                    be % 10 / 9, *wd, *zd, *map(float, lucky)])
    return np.array(out, dtype=np.float32)
