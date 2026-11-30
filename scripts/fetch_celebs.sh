#!/usr/bin/env bash
# ดึงรายชื่อคนไทยดังพร้อมวันเกิดจาก Wikidata (ต้องเปิด query.wikidata.org) ; ความดัง = จำนวนภาษาของ Wikipedia (sitelinks)
set -eu
OUT="$(dirname "$0")/../data/celebs_th.csv"
Q='SELECT ?p ?pLabel ?dob ?prec ?dod ?sl WHERE {
  ?p wdt:P27 wd:Q869; wikibase:sitelinks ?sl.
  ?p p:P569/psv:P569 ?v. ?v wikibase:timeValue ?dob; wikibase:timePrecision ?prec.
  OPTIONAL { ?p wdt:P570 ?dod }
  FILTER(?sl >= 3)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "th,en". }
}'
curl -s -m 170 -G https://query.wikidata.org/sparql --data-urlencode "query=$Q" -H "Accept: text/csv" -A "predic-lottery-research/0.1" -o "$OUT"
wc -l "$OUT"
