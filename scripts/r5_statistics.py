#!/usr/bin/env python3
"""Post-hoc simultaneous sensitivity analysis for eight R3/R4 F1 contrasts.
Query-paired percentile bootstrap, Bonferroni family coverage; not a new GPU run.
"""
import argparse,json,csv
from pathlib import Path
import numpy as np
from metrics import compute_em_f1

def main():
 p=argparse.ArgumentParser();p.add_argument('--r3',type=Path,required=True);p.add_argument('--r4',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 specs=[('R3',a.r3,'contrasts_pp_95ci'),('R4',a.r4,'paired_pp_pointwise_95ci')]; results=[]; rng=np.random.default_rng(2026)
 for stage,folder,field in specs:
  rows=[json.loads(l) for l in (folder/'predictions.jsonl').read_text().splitlines()]; g={}
  for r in rows:
   k=(r['condition'],r['query_id']); assert k not in g; assert np.allclose(compute_em_f1(r['prediction'],r['answer']),[r['em'],r['f1']]);g[k]=r
  assert len(g)==1800
  report=json.loads((folder/'summary.json').read_text()); ids=sorted({r['query_id'] for r in rows});assert len(ids)==300
  for pair,metrics in report[field].items():
   x,y=pair.split('_minus_'); d=np.array([g[x,i]['f1']-g[y,i]['f1'] for i in ids])*100; assert np.isclose(d.mean(),metrics['f1'][0]); boot=np.concatenate([d[rng.integers(0,len(d),size=(1000,len(d)))].mean(axis=1) for _ in range(100)])
   lo,hi=np.quantile(boot,[.05/16,1-.05/16]);results.append(dict(stage=stage,contrast=pair,delta_pp=float(d.mean()),pointwise_lo=metrics['f1'][1],pointwise_hi=metrics['f1'][2],bonferroni_lo=float(lo),bonferroni_hi=float(hi),excludes_zero=bool(lo>0 or hi<0)))
 assert len(results)==8
 a.out.mkdir(parents=True,exist_ok=True); (a.out/'r5_f1_sensitivity.json').write_text(json.dumps({'family':'Eight previously reported R3/R4 answer F1 contrasts; post-hoc sensitivity only','resamples':100000,'seed':2026,'per_interval_coverage':0.99375,'rows':results},indent=2));
 with (a.out/'r5_f1_sensitivity.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
 print(json.dumps(results,indent=2))
if __name__=='__main__':main()
