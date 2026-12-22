"""Per-MWE breakdown from results/*semeval-20.json for error analysis."""
import json, glob, collections
from pathlib import Path

rows=[]
for p in sorted(glob.glob("results/*semeval-20.json")):
    j=json.load(open(p))
    for r in j.get("predictions",[]):
        rows.append((j["model"], r["mwe"], r["gold"], r["pred"], r.get("raw","")))
# Aggregate
for model in sorted(set(m for m,_,_,_,_ in rows)):
    m_rows=[(mwe,gold,pred,raw) for m,mwe,gold,pred,raw in rows if m==model]
    by_mwe=collections.defaultdict(list)
    for mwe,gold,pred,raw in m_rows:
        by_mwe[mwe].append((gold,pred,raw))
    print(f"\n=== {model} ===")
    for mwe, items in sorted(by_mwe.items()):
        correct=sum(1 for g,p,_ in items if g==p)
        print(f"  {mwe:18s} {correct}/{len(items)} correct  gold:{collections.Counter(g for g,_,_ in items)} pred:{collections.Counter(p for _,p,_ in items)}")
        if correct==0 and len(items)>2:
            print(f"    e.g. gold={items[0][0]} raw={repr(items[0][2])[:80]}")
