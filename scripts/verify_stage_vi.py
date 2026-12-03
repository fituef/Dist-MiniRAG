from pathlib import Path
import json,csv,numpy as np
import sys
e=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'artifacts/stage_vi'
# Verify stored metrics independently from IDs and per-run traces.
load=lambda f:json.loads(f.read_text())
b= e/'b1'; traces=load(b/'traces.json'); runs=load(b/'runs.json'); summary=load(b/'summary.json'); assert len(traces)==1800 and len(runs)==6
for r in runs:
 t=[x for x in traces if (x['policy'],x['run'])==(r['policy'],r['run'])]; assert len(t)==len({x['query_id'] for x in t})==300
 for k,v in [('mean_ms',np.mean([x['latency_ms'] for x in t])),('p95_ms',np.percentile([x['latency_ms'] for x in t],95)),('mean_proto_kib',np.mean([x['proto_kib'] for x in t])),('recall_pct',100*np.mean([x['recall'] for x in t])),('as_pct',100*np.mean([x['all_support'] for x in t]))]: assert np.isclose(r[k],v)
for policy,z in summary.items():
 for k,v in z.items():assert np.isclose(v,np.mean([r[k] for r in runs if r['policy']==policy]))
counts=load(e/'b4/corpus_counts.json'); results={}
for kind,meta in zip(['2wiki','musique'],counts):
 d=e/'b4'/kind; ids=load(d/'paragraph_ids.json'); q=load(d/'query_ids.json'); gold={x['id']:set(x['gold_ids']) for x in q}; assert len(ids)==len(set(ids))==meta['unique_paragraphs']; assert len(q)==len(gold)==300; assert all(g<=set(ids) for g in gold.values()); rows=list(csv.DictReader(open(d/'retrieval_summary.csv'))); results[kind]=rows
 for i,r in enumerate(rows,1):
  t=load(d/f'traces_{i:02d}.json'); assert len(t)==300 and {x['query_id'] for x in t}==set(gold)
  vals=[]
  for x in t:
   h=x['retrieved_ids']; g=gold[x['query_id']]; assert len(h)==len(set(h))<=10 and set(h)<=set(ids)
   vals.append((len(g&set(h))/len(g),int(g<=set(h)),next((1/(j+1) for j,a in enumerate(h) if a in g),0)))
  for k,v in zip(['recall_at_10_pct','all_support_at_10_pct','mrr_pct'],100*np.mean(vals,axis=0)):assert np.isclose(float(r[k]),v)
print('PASS 1800 RPC traces, 6000 external traces, 20 summary rows')
