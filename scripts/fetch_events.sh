#!/usr/bin/env bash
# ดึงเหตุการณ์ใหญ่ในไทย (อุบัติเหตุ/ภัยพิบัติ/การเมือง ฯลฯ) พร้อมวันที่และจำนวนผู้เสียชีวิตจาก Wikidata
set -eu
OUT="$(dirname "$0")/../data/events_th.csv"
Q='SELECT ?e ?eLabel ?t ?prec ?dead ?inj ?sl WHERE {
  ?e wdt:P17 wd:Q869; wikibase:sitelinks ?sl.
  { ?e p:P585/psv:P585 ?v } UNION { ?e p:P580/psv:P580 ?v }
  ?v wikibase:timeValue ?t; wikibase:timePrecision ?prec.
  OPTIONAL { ?e wdt:P1120 ?dead } OPTIONAL { ?e wdt:P1339 ?inj }
  VALUES ?cls { wd:Q3839081 wd:Q171558 wd:Q8065 wd:Q2223653 wd:Q8068 wd:Q273120 wd:Q45382 wd:Q744913 wd:Q3199915 wd:Q124757 wd:Q40231 wd:Q7944 wd:Q168983 wd:Q132821 wd:Q178561 }
  ?e wdt:P31 ?cls.
  FILTER(?sl >= 2)
  SERVICE wikibase:label { bd:serviceParam wikibase:language "th,en". }
}'
curl -s -m 170 -G https://query.wikidata.org/sparql --data-urlencode "query=$Q" -H "Accept: text/csv" -A "predic-lottery-research/0.1" -o "$OUT" -w "%{http_code}\n"
wc -l "$OUT"
