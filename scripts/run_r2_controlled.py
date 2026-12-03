#!/usr/bin/env python3
"""R2 controlled comparison; demo is synthetic, never a publication result."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dist_minirag.routing import score_shards, select_shards
from dist_minirag.local_index import LocalShardIndex, global_max_score_fusion, _HAS_FAISS
from dist_minirag.metrics import compute_query_retrieval_metrics, paired_bootstrap_ci

def read(p): return json.loads(Path(p).read_text())
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(); p.add_argument('--demo',action='store_true'); p.add_argument('--inputs',type=Path); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
 if a.demo == bool(a.inputs): p.error('choose exactly one of --demo or --inputs')
 if a.demo:
  from run_in_memory_demo import build_synthetic_multihop_corpus
  from dist_minirag.in_memory_harness import InMemoryCluster
  from dist_minirag.entities import match_query_entities_in_vocab
  chunks,x,qs,y=build_synthetic_multihop_corpus(); c=InMemoryCluster(chunks,x,8); owners=c.owner_map; directory=c.directory; vocab=set().union(*c.shard_entity_sets)
  for q in qs: q['entities']=match_query_entities_in_vocab(q['query'],vocab)
  hashes={}
 else:
  names=['passages.json','queries.json','vectors.npz','directory.json']; hashes={n:digest(a.inputs/n) for n in names}; chunks=read(a.inputs/names[0]); qs=read(a.inputs/names[1]); directory=read(a.inputs/names[3]); owners=read(ROOT/'artifacts/stage2_diagnostics/v42_owner_map_m8.json'); hashes['archived_owner_map']=digest(ROOT/'artifacts/stage2_diagnostics/v42_owner_map_m8.json')
  with np.load(a.inputs/names[2],allow_pickle=False) as z:
   x=z['passage_vectors']; y=z['query_vectors']; assert list(z['passage_ids'])==[c['chunk_id'] for c in chunks]; assert list(z['query_ids'])==[q['id'] for q in qs]
  if (x.shape,y.shape)!=((8819,384),(300,384)): raise ValueError('Stage III shape mismatch')
 ids=[c['chunk_id'] for c in chunks]; qids=[q['id'] for q in qs]
 if len(set(ids))!=len(ids) or set(ids)!=set(owners) or len(set(qids))!=len(qids): raise ValueError('ID mismatch')
 if not all(q['gold_ids'] and set(q['gold_ids'])<=set(ids) and isinstance(q['entities'],list) for q in qs): raise ValueError('missing gold or matched entities')
 if not all(np.isfinite(v).all() and np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4) for v in [x,y]): raise ValueError('vectors not finite unit vectors')
 directory=sorted(directory,key=lambda d:d['worker_id']); assert [d['worker_id'] for d in directory]==list(range(8)); cent=np.asarray([d['centroid'] for d in directory],dtype=np.float32); ents=[set(d['top_entities']) for d in directory]; assert cent.shape==(8,x.shape[1]) and np.isfinite(cent).all()
 workers=[]
 for m in range(8):
  ix=[i for i,c in enumerate(chunks) if owners[c['chunk_id']]==m]; workers.append(LocalShardIndex(m,[chunks[i] for i in ix],x[ix],{}))
 mix=set(sorted(qids,key=lambda s:(hashlib.sha256(('2026:'+s).encode()).hexdigest(),s))[:round(.06*len(qs))]); records=[]
 policies=[('broadcast','unbounded',.35,'broadcast',8),('unbounded_fixed6','unbounded',.35,'fixed',6),('unbounded_sm','unbounded',.35,'score_mass',0),('norm_fixed5','normalized',.2,'fixed',5),('norm_fixed6','normalized',.2,'fixed',6),('norm_fixed7','normalized',.2,'fixed',7),('norm_sm','normalized',.2,'score_mass',0),('norm_mix','normalized',.2,'fixed',6)]
 for q,v in zip(qs,y):
  hits=[w.search(v,top_k=10,use_graph=False) for w in workers]
  for name,mode,weight,policy,k in policies:
   scores=score_shards(v,q['entities'],cent,ents,mode,weight); selected,_=select_shards(scores,policy,k+int(name=='norm_mix' and q['id'] in mix),.8,.2); lists=[hits[m] for m in selected]; fused=global_max_score_fusion(lists,10); retrieved=[h.chunk_id for h in fused]; metrics=compute_query_retrieval_metrics(retrieved,set(q['gold_ids']),owners,set(selected)); assert metrics['recall_at_k']<=metrics['owner_cov_u']+1e-9
   records.append(dict(policy=name,query_id=q['id'],fanout=len(selected),est_kib=sum(len(h.text.encode()) for l in lists for h in l)/1024,scanned_vectors=sum(len(workers[m].chunks) for m in selected),selected=json.dumps(selected),retrieved=json.dumps(retrieved),**metrics))
 metrics=['fanout','est_kib','scanned_vectors','recall_at_k','all_support_at_k','mrr','owner_cov_u']; groups={n:[r for r in records if r['policy']==n] for n,*_ in policies}; summary={n:{m:float(np.mean([r[m] for r in rr])) for m in metrics} for n,rr in groups.items()}; contrasts={n:{m:paired_bootstrap_ci([r[m] for r in groups['norm_sm']],[r[m] for r in groups[n]],scale=100 if m in metrics[3:] else 1) for m in metrics} for n in ['norm_fixed6','norm_fixed7','norm_mix']}; refs={'broadcast':(8,88,77.67,100),'unbounded_fixed6':(6,87.83,77.33,99.33),'unbounded_sm':(4.81,83.83,72.33,94.67),'norm_fixed5':(5,86.67,75.67,97.83),'norm_sm':(6.06,87.83,77.33,99.17)}; checks={n:all(abs(v-r)<=.006 for v,r in zip([summary[n]['fanout'],*[100*summary[n][m] for m in ['recall_at_k','all_support_at_k','owner_cov_u']]],ref)) for n,ref in refs.items()}
 a.out.mkdir(parents=True,exist_ok=True)
 with (a.out/'query_traces.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 report=dict(status='SYNTHETIC_ONLY' if a.demo else ('AGGREGATES_MATCH_PROVENANCE_STILL_REQUIRED' if all(checks.values()) else 'REPLAY_MISMATCH_DO_NOT_PUBLISH'),backend='faiss' if _HAS_FAISS else 'numpy',hashes=hashes,summary=summary,contrasts=contrasts,archived_aggregate_checks=None if a.demo else checks,notes='Cached local results; no latency benchmark. Quality fractions 0–1; CI quality differences in percentage points. Mixture budget based on archived 6.06.')
 (a.out/'report.json').write_text(json.dumps(report,indent=2)); print(report['status'],len(records),report['backend'])
if __name__=='__main__': main()
