#!/usr/bin/env bash
# ดึงผลสลากกินแบ่งรัฐบาลจาก vicha-w/thai-lotto-archive (ลองทุกวันที่ที่อาจเป็นวันออกรางวัล)
set -u
OUT="$(dirname "$0")/../data/raw"; mkdir -p "$OUT"
BASE=https://raw.githubusercontent.com/vicha-w/thai-lotto-archive/master/lottonumbers
python3 - <<'PY' | xargs -P 16 -I{} bash -c '
d={}; f='"$OUT"'/$d.txt
[ -s "$f" ] && exit 0
c=$(curl -s -m 30 -o "$f" -w "%{http_code}" '"$BASE"'/$d.txt)
[ "$c" = 200 ] || rm -f "$f"'
import datetime as dt
d=dt.date(2007,1,1); end=dt.date.today()
while d<=end:
    if d.day in (1,2,15,16,17,30,31): print(d.isoformat())
    d+=dt.timedelta(days=1)
PY
ls "$OUT" | wc -l
