"""Recompute aggregate EM/F1/AS from text-free scores. Does not verify answer scoring."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for stage in ['r3','r4']:
 d=ROOT/'artifacts'/stage;rows=list(csv.DictReader((d/'scored_predictions.csv').open()));assert len(rows)==1800 and len({(r['query_id'],r['condition']) for r in rows})==1800
 summary=json.loads((d/'summary.json').read_text())['summary']
 for s in summary:
  group=[r for r in rows if r['condition']==s['condition']];assert len(group)==s['n']==300
  for m in ['em','f1']: assert np.isclose(np.mean([float(r[m]) for r in group]),s.get(m,s.get(m.upper())))
  assert np.isclose(np.mean([int(r['gold_count'])==2 for r in group]),s['AS'])
 print(stage,'PASS aggregate verification (stored scores, not raw answers)')
