"""เหตุการณ์ใหญ่ (Wikidata + รายการที่คัดเอง) -> แผนที่เลขที่คนตี 100 ช่องต่อแต่ละงวด"""
import os, numpy as np, pandas as pd

D = os.path.join(os.path.dirname(__file__), "..", "data")
POST = 21   # หลังเหตุการณ์กี่วันที่คนยังตีเลขจากข่าว
WIN = 3     # รอบวันครบรอบ


def load_events():
    w = pd.read_csv(os.path.join(D, "events_th.csv"))
    w = w[w.prec == 11]
    w = pd.DataFrame({"date": pd.to_datetime(w.t, utc=True).dt.tz_localize(None), "dead": w.dead,
                      "w": np.log1p(w.sl)})
    c = pd.read_csv(os.path.join(D, "events_curated.csv"))
    c = pd.DataFrame({"date": pd.to_datetime(c.date), "dead": c.dead, "w": 3.0})
    return pd.concat([w, c]).dropna(subset=["date"]).reset_index(drop=True)


def _add(S, i, nums, wt):
    for n in nums:
        S[i, n % 100] += wt
        r = f"{n % 100:02d}"[::-1]
        S[i, int(r)] += wt


def event_maps(dates):
    ev = load_events()
    S = np.zeros((len(dates), 100), dtype=np.float32)
    for i, D0 in enumerate(pd.to_datetime(list(dates))):
        for r in ev.itertuples():
            lag = (D0 - r.date).days
            be = r.date.year + 543
            if 0 <= lag <= POST:                                  # ช่วงข่าวสดๆ: วัน/เดือน/ปี/ยอดผู้เสียชีวิต
                nums = [r.date.day, r.date.month, be]
                if pd.notna(r.dead):
                    nums.append(int(r.dead))
                _add(S, i, nums, r.w / (1 + lag / 7))
            if D0.year > r.date.year:                             # ครบรอบ: เลขเดิม + จำนวนปีที่ผ่านมา
                for off in range(-WIN, WIN + 1):
                    t = D0 + pd.Timedelta(days=off)
                    if (t.month, t.day) == (r.date.month, r.date.day):
                        _add(S, i, [r.date.day, r.date.month, be, D0.year - r.date.year], r.w * 0.5 / (1 + abs(off)))
    return S
