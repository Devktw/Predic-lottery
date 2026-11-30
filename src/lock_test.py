"""ทดสอบสมมติฐาน "หวยล็อก": เลขท้าย 2 ตัวตรงกับเลขจากวันสำคัญ/วันที่ออก บ่อยกว่าสุ่มไหม (permutation test)"""
import datetime as dt
import numpy as np
from data import load_draws

rng = np.random.default_rng(0)
df = load_draws()
two = df["two"].values
dates = list(df["date"].dt.date)

# (วัน, เดือน, ปีเกิด/เหตุการณ์ พ.ศ., ชื่อ)
SIG = [(28, 7, 2495, "ร.10 พระราชสมภพ"), (3, 6, 2521, "สมเด็จพระราชินี"), (5, 12, 2470, "ร.9 พระราชสมภพ"),
       (12, 8, 2475, "สมเด็จพระพันปีหลวง"), (2, 4, 2498, "เจ้าฟ้าสิรินธร"), (4, 7, 2500, "เจ้าฟ้าจุฬาภรณ์"),
       (7, 12, 2521, "เจ้าฟ้าพัชรกิติยาภา"), (29, 4, 2548, "เจ้าฟ้าทีปังกร"), (4, 5, 2562, "พระราชพิธีบรมราชาภิเษก"),
       (13, 10, 2559, "ร.9 สวรรคต"), (1, 12, 2559, "ร.10 ขึ้นครองราชย์"),
       (1, 1, 0, "ปีใหม่"), (16, 1, 0, "วันครู"), (6, 4, 0, "จักรี"), (13, 4, 0, "สงกรานต์"), (14, 4, 0, "สงกรานต์"),
       (15, 4, 0, "สงกรานต์"), (1, 5, 0, "แรงงาน"), (10, 12, 0, "รัฐธรรมนูญ"), (31, 12, 0, "สิ้นปี")]


def cands(d, m, yy):
    """เลขที่คนมัก "ตี" จากวันที่: วัน, เดือน, ปี พ.ศ.2หลัก, กลับเลข, ผลรวมวัน+เดือน"""
    fmt = lambda n: f"{n % 100:02d}"
    base = {fmt(d), fmt(m), fmt(yy), fmt(d + m), fmt(d + yy), fmt(m + yy), fmt(d + m + yy)}
    return base | {s[::-1] for s in base}


def draw_cands(date):
    be = date.year + 543
    return cands(date.day, date.month, be)


def sig_cands(date, win):
    s, hit = set(), []
    for d, m, by, name in SIG:
        for y in (date.year - 1, date.year, date.year + 1):
            try:
                if abs((dt.date(y, m, d) - date).days) <= win:
                    s |= cands(d, m, (by if by else y + 543)); hit.append(name)
            except ValueError:
                pass
    return s, hit


def perm_test(sets, label, n_perm=20000):
    inset = lambda t: np.mean([x in s for x, s in zip(t, sets) if s] or [0])
    mask = np.array([bool(s) for s in sets]); k = mask.sum()
    sub = [s for s in sets if s]; obs_t = two[mask]
    obs = np.mean([x in s for x, s in zip(obs_t, sub)])
    exp = np.mean([len(s) / 100 for s in sub])
    null = np.array([np.mean([x in s for x, s in zip(rng.permutation(two)[:k], sub)]) for _ in range(2000)])
    p = (np.sum(null >= obs) + 1) / (len(null) + 1)
    print(f"{label:<44} n={k:>3}  ตรง={obs:6.1%} คาดตามสุ่ม={exp:6.1%}  p={p:.3f}")


print(f"ทดสอบ {len(df)} งวด\n")
print("— สมมติฐาน 1: เลขท้าย 2 ตัวตรงกับเลขจากวันที่ออกรางวัลเอง (วัน/เดือน/ปี พ.ศ./กลับเลข/ผลรวม)")
perm_test([draw_cands(d) for d in dates], "วันที่ออกรางวัล")
print("\n— สมมติฐาน 2: ตรงกับเลขจากวันสำคัญ (ราชวงศ์/วันหยุด) ที่อยู่ใกล้วันออก")
for win in (0, 1, 3, 7):
    perm_test([sig_cands(d, win)[0] for d in dates], f"วันสำคัญห่างไม่เกิน {win} วัน")

print("\n— สมมติฐาน 3: ความสัมพันธ์ในตัวผลเอง (pattern)")
chi = lambda a: ((np.bincount(a, minlength=100) - len(a) / 100) ** 2 / (len(a) / 100)).sum()
v = np.array([int(x) for x in two]); obs = chi(v)
null = np.array([chi(rng.integers(0, 100, len(v))) for _ in range(5000)])
print(f"{'เลข 00-99 กระจายสม่ำเสมอ (chi-square)':<44} chi2={obs:6.1f}  p={np.mean(null>=obs):.3f}")
def lag_hit(f, lag, label):
    obs = np.mean([f(v[i - lag], v[i]) for i in range(lag, len(v))])
    null = np.array([np.mean([f(a, b) for a, b in zip(w[:-lag], w[lag:])]) for w in (rng.permutation(v) for _ in range(3000))])
    print(f"{label:<44} ตรง={obs:6.1%}  p={(np.sum(null>=obs)+1)/(len(null)+1):.3f}")
lag_hit(lambda a, b: a == b, 1, "เลขซ้ำกับงวดก่อน")
lag_hit(lambda a, b: a == (b % 10) * 10 + b // 10, 1, "เลขกลับของงวดก่อน")
lag_hit(lambda a, b: a // 10 == b // 10, 1, "เลขหน้าซ้ำงวดก่อน")
lag_hit(lambda a, b: a % 10 == b % 10, 1, "เลขท้ายซ้ำงวดก่อน")
lag_hit(lambda a, b: a == b, 2, "เลขซ้ำกับ 2 งวดก่อน")
f2 = np.array([int(x[-2:]) for x in df["first"]])
obs = np.mean(f2 == v); null = np.array([np.mean(rng.permutation(f2) == v) for _ in range(3000)])
print(f"{'เลขท้าย 2 ตัว = 2 ตัวท้ายของรางวัลที่ 1':<44} ตรง={obs:6.1%}  p={(np.sum(null>=obs)+1)/(len(null)+1):.3f}")
print("\nหมายเหตุ: ทดสอบหลายข้อพร้อมกัน คาดว่ามีบางข้อได้ p<0.05 จากความบังเอิญล้วนๆ (ประมาณ 1 ใน 20)")


# ---------- รอบที่ 2: เพิ่ม "พระชนมายุ/อายุ" ตามที่ข่าวรายงาน ----------
print("\n\n=== รอบที่ 2: ตีเลขจากพระชนมายุ (ปีที่ออก − ปีเกิด ค.ศ.) ===")
PEOPLE = {"ร.10": (1952, 7, 28), "สมเด็จพระราชินี": (1978, 6, 3), "สมเด็จพระพันปีหลวง": (1932, 8, 12),
          "เจ้าฟ้าสิรินธร": (1955, 4, 2), "เจ้าฟ้าจุฬาภรณ์": (1957, 7, 4),
          "เจ้าฟ้าพัชรกิติยาภา": (1978, 12, 7), "เจ้าฟ้าทีปังกร": (2005, 4, 29)}
fmt2 = lambda n: f"{n % 100:02d}"


def age_cands(date, person):
    by, bm, bd = PEOPLE[person]
    diff = date.year - by                                       # นับเป็นพรรษา (ปีที่เท่าไร)
    real = diff - ((date.month, date.day) < (bm, bd))           # อายุเต็มปี
    return {fmt2(diff), fmt2(real), fmt2(diff + 1)}


all_age = [set().union(*(age_cands(d, p) for p in PEOPLE)) for d in dates]
perm_test(all_age, "เลขอายุของทุกพระองค์ (ทุกงวด)")
for p in PEOPLE:
    perm_test([age_cands(d, p) for d in dates], f"อายุ {p} (ทุกงวด)")
print("\n— เฉพาะงวดที่อยู่ใกล้วันเกิดของพระองค์นั้น (±15 วัน)")
for p, (by, bm, bd) in PEOPLE.items():
    sets = []
    for d in dates:
        near = any(abs((dt.date(y, bm, bd) - d).days) <= 15 for y in (d.year - 1, d.year, d.year + 1))
        sets.append(age_cands(d, p) | cands(bd, bm, by + 543) if near else set())
    perm_test(sets, f"ใกล้วันเกิด {p}: อายุ+วัน/เดือน/ปี")
print("\n— ข้อความข่าว: 16 มิ.ย. 2569 ออก 48 (พระชนมายุเจ้าฟ้าพัชรกิติยาภา) เช็กในข้อมูล:",
      df.loc[df.date == "2026-06-16", "two"].tolist(), age_cands(dt.date(2026, 6, 16), "เจ้าฟ้าพัชรกิติยาภา"))
print("จำนวนการทดสอบรอบนี้ ~16 ข้อ → เกณฑ์ Bonferroni p<0.003 ถึงจะเชื่อได้")
