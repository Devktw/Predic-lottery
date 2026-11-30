"""walk-forward backtest: ทายเลขท้าย 2 ตัว (tens, units แยกกัน 10 คลาสต่อหลัก)"""
import sys, warnings
import numpy as np, torch, torch.nn as nn
import lightgbm as lgb
import os
from data import load_draws, astro_features, belief_features
from celebs import celeb_maps, digit_feats
from events import event_maps

warnings.filterwarnings("ignore")
torch.manual_seed(0); np.random.seed(0)
LAG, N_TEST, STEP = 8, int(os.environ.get('NTEST', 120)), 20

df = load_draws()
MODE = os.environ.get("FEATURES", "all")   # astro | belief | all
fa, fb = astro_features(df["date"]), belief_features(df["date"])
fc = digit_feats(celeb_maps(df["date"]))
fe = digit_feats(event_maps(df["date"]))
A = {"astro": fa, "belief": fb, "celeb": fc, "all": np.hstack([fa, fb]), "event": fe, "everything": np.hstack([fa, fb, fc, fe])}[MODE]
print("ชุด feature:", MODE, A.shape[1], "คอลัมน์")
T, U = df["tens"].values, df["units"].values
n = len(df)
print(f"จำนวนงวด {n}  ช่วง {df.date.min().date()} ถึง {df.date.max().date()}  ทดสอบ {N_TEST} งวดสุดท้าย")


def tab(i):  # feature แบบตาราง: ดวงดาว + เลขงวดก่อนๆ
    lag = [T[i - k] for k in range(1, LAG + 1)] + [U[i - k] for k in range(1, LAG + 1)]
    return np.concatenate([A[i], lag])

X = np.array([tab(i) if i >= LAG else np.zeros(A.shape[1] + 2 * LAG) for i in range(n)])


class Seq(nn.Module):
    def __init__(self, kind, d=32):
        super().__init__()
        self.kind = kind
        self.emb_t, self.emb_u = nn.Embedding(10, d), nn.Embedding(10, d)
        self.astro = nn.Linear(A.shape[1], d)
        if kind == "lstm":
            self.enc = nn.LSTM(d, d, batch_first=True)
        else:
            self.pos = nn.Parameter(torch.zeros(LAG + 1, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 2, 64, 0.2, batch_first=True), 2)
        self.head = nn.Linear(d, 20)

    def forward(self, t, u, a):
        x = self.emb_t(t) + self.emb_u(u)                      # (B,LAG,d)
        x = torch.cat([x, self.astro(a)[:, None]], 1)          # ต่อด้วย token ดวงดาวของงวดที่จะทาย
        if self.kind == "lstm":
            h = self.enc(x)[0][:, -1]
        else:
            h = self.enc(x + self.pos)[:, -1]
        o = self.head(h)
        return o[:, :10], o[:, 10:]


def seq_batch(idx):
    t = torch.tensor(np.array([[T[i - k] for k in range(LAG, 0, -1)] for i in idx]))
    u = torch.tensor(np.array([[U[i - k] for k in range(LAG, 0, -1)] for i in idx]))
    return t, u, torch.tensor(A[idx])


def fit_pred_nn(kind, tr, te):
    m = Seq(kind); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    t, u, a = seq_batch(tr); yt, yu = torch.tensor(T[tr]), torch.tensor(U[tr])
    for _ in range(30):
        m.train(); perm = torch.randperm(len(tr))
        for b in perm.split(32):
            lt, lu = m(t[b], u[b], a[b])
            loss = nn.functional.cross_entropy(lt, yt[b]) + nn.functional.cross_entropy(lu, yu[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        lt, lu = m(*seq_batch(te))
    return lt.softmax(-1).numpy(), lu.softmax(-1).numpy()


def fit_pred_lgb(tr, te):
    out = []
    for y in (T, U):
        m = lgb.LGBMClassifier(n_estimators=60, learning_rate=0.05, num_leaves=4, min_child_samples=15,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1)
        m.fit(X[tr], y[tr])
        p = np.full((len(te), 10), 1e-6); p[:, m.classes_] = m.predict_proba(X[te]); out.append(p)
    return out


def fit_pred_freq(tr, te):
    return [np.tile((np.bincount(y[tr], minlength=10) + 1) / (len(tr) + 10), (len(te), 1)) for y in (T, U)]


def fit_pred_rand(tr, te):
    return [np.full((len(te), 10), 0.1)] * 2


MODELS = {"สุ่ม": fit_pred_rand, "เลขที่ออกบ่อยสุด": fit_pred_freq, "LightGBM+ดวงดาว": fit_pred_lgb,
          "LSTM+ดวงดาว": lambda tr, te: fit_pred_nn("lstm", tr, te),
          "Transformer+ดวงดาว": lambda tr, te: fit_pred_nn("transformer", tr, te)}

start = n - N_TEST
res = {k: {"ll": [], "top1": 0, "top5": 0, "top10": 0} for k in MODELS}
for s in range(start, n, STEP):
    tr, te = np.arange(LAG, s), np.arange(s, min(s + STEP, n))
    for name, fn in MODELS.items():
        pt, pu = fn(tr, te)
        P = pt[:, :, None] * pu[:, None, :]                    # ความน่าจะเป็นเลข 00-99
        P = P.reshape(len(te), 100); true = T[te] * 10 + U[te]
        rank = (-P).argsort(1)
        r = res[name]
        r["ll"] += list(-np.log(P[np.arange(len(te)), true] + 1e-12))
        for k, key in ((1, "top1"), (5, "top5"), (10, "top10")):
            r[key] += int(sum(true[i] in rank[i, :k] for i in range(len(te))))
    print(f"เสร็จ block ที่ {s}", flush=True)

N = N_TEST
print(f"\n{'โมเดล':<22}{'top1':>8}{'top5':>8}{'top10':>8}{'logloss':>10}   (สุ่ม: 1% / 5% / 10%, logloss {np.log(100):.3f})")
for k, r in res.items():
    print(f"{k:<22}{r['top1']/N:>8.1%}{r['top5']/N:>8.1%}{r['top10']/N:>8.1%}{np.mean(r['ll']):>10.3f}")
