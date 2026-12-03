#!/usr/bin/env python3
"""New IV-A-style external evaluation, NOT a reconstruction of original IV-A identity."""
import argparse, json, hashlib, random, sys, os
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from run_stage4_experiments import deduplicate_paragraph
from dist_minirag.in_memory_harness import InMemoryCluster
from dist_minirag.local_index import _HAS_FAISS

def rows_of(obj):
 if isinstance(obj,list):return obj
 if isinstance(obj,dict):
  lengths={len(v) for v in obj.values()};assert len(lengths)==1
  return [dict(zip(obj,vs)) for vs in zip(*obj.values())]
 raise ValueError('Unknown nested schema')

def convert(r,kind):
 local={};gold=set(); titles={}; count=0
 if kind=='2wiki':
  for p in rows_of(r['context']):
   title=p['title'];ss=p['sentences'];cid,text=deduplicate_paragraph(title,ss);local[cid]={'chunk_id':cid,'text':text};titles.setdefault(title,set()).add(cid);count+=1
  g={p['title'] for p in rows_of(r['supporting_facts'])}
  if not g or any(len(titles.get(t,set()))!=1 for t in g):return None
  gold=set().union(*(titles[t] for t in g));group=r.get('type','unknown')
 else:
  if not r.get('answerable',True):return None
  for p in rows_of(r['paragraphs']):
   cid,text=deduplicate_paragraph(p['title'],[p['paragraph_text']]);local[cid]={'chunk_id':cid,'text':text};count+=1
   if p['is_supporting']:gold.add(cid)
  group=str(len(r['question_decomposition']))+'hop'
  if group not in ('2hop','3hop','4hop'):return None
 if not gold or not gold<=set(local):return None
 return {'id':str(r.get('id',r.get('_id'))),'query':r['question'],'gold_ids':sorted(gold),'type':group},local,count

def prepare(ds,kind):
 order=list(range(len(ds)));random.Random(2026).shuffle(order);seen=set();ids=set();qs=[];pool={};raw=0;rejected=0
 for i in order:
  z=convert(ds[i],kind)
  if z is None:rejected+=1;continue
  q,local,n=z
  if q['id']=='None':raise ValueError('Missing dataset ID')
  if q['query'] in seen or q['id'] in ids:continue
  seen.add(q['query']);ids.add(q['id']);qs.append(q);raw+=n
  for cid,p in local.items():
   if cid in pool:assert pool[cid]==p,'hash collision'
   pool[cid]=p
  if len(qs)==300:break
 assert len(qs)==300 and all(set(q['gold_ids'])<=set(pool) for q in qs)
 return qs,list(pool.values()),raw,rejected

def main():
 from datasets import load_dataset
 from huggingface_hub import HfApi
 from sentence_transformers import SentenceTransformer
 import pandas as pd,torch,faiss,datasets,sklearn
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--device',default='cuda');a.add_argument('--counts-only',action='store_true');a=a.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 api=HfApi();model_rev='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a';model=None
 sources=[('2wiki','framolfese/2WikiMultihopQA',None),('musique','awinml/musique',None)];counts=[]
 for kind,repo,config in sources:
  rev=api.dataset_info(repo).sha;ds=load_dataset(repo,config,split='validation',revision=rev);qs,chunks,raw,rejected=prepare(ds,kind);d=a.out/kind;d.mkdir(exist_ok=True)
  meta={'status':'NEW_EXTERNAL_POOL_NOT_ORIGINAL_IV_A','dataset':repo,'revision':rev,'fingerprint':ds._fingerprint,'split':'validation','sample_seed':2026,'partition_seed':42,'sampling':'first 300 valid unique question texts/IDs in seeded shuffle; pool is union of their contexts; no original ID list available','queries':len(qs),'raw_paragraph_occurrences':raw,'unique_paragraphs':len(chunks),'rejected_invalid_rows_before_sample_complete':rejected,'strata':dict(Counter(q['type'] for q in qs)),'gold_counts':dict(Counter(len(q['gold_ids']) for q in qs)),'deduplication':'repository deduplicate_paragraph: first 16 hex SHA256(title||title: joined stripped sentences); MuSiQue paragraph_text treated as one sentence','model_revision':model_rev,'versions':{'datasets':datasets.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'faiss':faiss.__version__,'torch':torch.__version__}}
  (d/'provenance.json').write_text(json.dumps(meta,indent=2));(d/'query_ids.json').write_text(json.dumps([{'id':q['id'],'type':q['type'],'gold_ids':q['gold_ids']} for q in qs],indent=2));(d/'paragraph_ids.json').write_text(json.dumps([c['chunk_id'] for c in chunks]));counts.append(meta);print(json.dumps(meta,indent=2),flush=True)
  if a.counts_only:continue
  assert _HAS_FAISS,'FAISS required for this new external benchmark'
  if model is None:model=SentenceTransformer('BAAI/bge-small-en-v1.5',revision=model_rev,device=a.device)
  encode=lambda xs:np.asarray(model.encode(xs,batch_size=64,normalize_embeddings=True,show_progress_bar=True),dtype=np.float32)
  x=encode([c['text'] for c in chunks]);y=encode([q['query'] for q in qs]);clusters={p:InMemoryCluster(chunks,x,8,placement=p,seed=42) for p in ['hash','semantic']}
  for p,c in clusters.items():(d/f'owners_{p}.json').write_text(json.dumps(c.owner_map))
  policies=[('Dense Broadcast','semantic','broadcast',8,'unbounded',.35,False,.02,True),('Hash Fixed-3 (Dense)','hash','fixed',3,'unbounded',.35,False,.02,True),('Semantic Fixed-3 (Dense)','semantic','fixed',3,'unbounded',.35,False,.02,True),('Semantic Fixed-3 (Vector-only)','semantic','fixed',3,'vector_only',0,False,.02,True),('Dense Fixed-5','semantic','fixed',5,'unbounded',.35,False,.02,True),('Dense Fixed-5 (Vector-only)','semantic','fixed',5,'vector_only',0,False,.02,True),('Dense Score-mass (Unbounded)','semantic','score_mass',8,'unbounded',.35,False,.02,True),('Dense Score-mass (Normalized)','semantic','score_mass',8,'normalized',.20,False,.02,True),('Graph Fixed-5 (unpruned)','semantic','fixed',5,'unbounded',.35,True,.10,False),('Graph Fixed-5 (pruned)','semantic','fixed',5,'unbounded',.35,True,.02,True)]
  results=[]
  for name,p,mode,k,cm,w,graph,b1,prune in policies:
   res=clusters[p].evaluate(qs,y,policy=mode,fixed_k=k,coordinator_mode=cm,entity_weight=w,use_graph=graph,b1=b1,b2=b1/2,prune_hubs=prune,timed_repeats=1);tr=res.pop('per_query');assert len(tr)==300;results.append({'policy':name,**res});(d/(f'traces_{len(results):02d}.json')).write_text(json.dumps(tr));pd.DataFrame(results).to_csv(d/'retrieval_summary.csv',index=False)
 (a.out/'corpus_counts.json').write_text(json.dumps(counts,indent=2))
if __name__=='__main__':main()
