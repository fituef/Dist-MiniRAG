#!/usr/bin/env python3
"""Rebuild Stage V from pinned upstream dataset/model. Not a byte-identical replay.
This writes a fresh candidate; frozen checksums must be compared independently.
"""
import argparse, json, random, hashlib, sys
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dist_minirag.partitioner import assign_semantic_shards,recompute_centroids
from dist_minirag.entities import extract_entities,match_query_entities_in_vocab
from run_stage4_experiments import deduplicate_paragraph

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args()
 if a.out.exists() and any(a.out.iterdir()): p.error('output must be empty to avoid overwriting frozen inputs')
 from datasets import load_dataset
 from sentence_transformers import SentenceTransformer
 rev='1908d6afbbead072334abe2965f91bd2709910ab'; model_rev='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
 ds=load_dataset('hotpotqa/hotpot_qa','distractor',split='validation',revision=rev); rows=[]
 for r in ds:
  local={}; titles={}
  for title,ss in zip(r['context']['title'],r['context']['sentences']):
   cid,text=deduplicate_paragraph(title,ss);local[cid]={'chunk_id':cid,'text':text};titles.setdefault(title,set()).add(cid)
  gold=set(r['supporting_facts']['title'])
  if not gold or not gold<=set(titles) or any(len(titles[t])!=1 for t in gold):continue
  q={'id':r['id'],'query':r['question'],'gold_ids':sorted(set().union(*(titles[t] for t in gold))),'type':r.get('type'),'answer':r['answer']};rows.append((q,local))
 random.Random(2026).shuffle(rows);seen=set();unique=[]
 for q,local in rows:
  if q['query'] not in seen:seen.add(q['query']);unique.append((q,local))
  if len(unique)==900:break
 assert len(unique)==900
 pool={}
 for _,local in unique:pool.update(local)
 chunks=list(pool.values());qs=[q for q,_ in unique[600:900]];ids=[c['chunk_id'] for c in chunks];assert len(ids)==8819 and len(qs)==300
 m=SentenceTransformer('BAAI/bge-small-en-v1.5',revision=model_rev,device=a.device)
 def encode(texts):return np.asarray(m.encode(texts,batch_size=64,normalize_embeddings=True,show_progress_bar=True,convert_to_numpy=True),dtype=np.float32)
 x=encode([c['text'] for c in chunks]);y=encode([q['query'] for q in qs]);assign,_=assign_semantic_shards(x,8,seed=42);cent=recompute_centroids(x,assign,8);owners={i:int(v) for i,v in zip(ids,assign)};counts=[Counter() for _ in range(8)]
 for c,k in zip(chunks,assign):counts[int(k)].update(set(extract_entities(c['text'])))
 directory=[{'worker_id':k,'centroid':cent[k].tolist(),'top_entities':sorted(counts[k],key=lambda e:(-counts[k][e],e))[:200]} for k in range(8)]
 vocab=set().union(*(set(d['top_entities']) for d in directory))
 for q in qs:q['entities']=sorted(match_query_entities_in_vocab(q['query'],vocab))
 a.out.mkdir(parents=True,exist_ok=True)
 for name,obj in [('passages.json',chunks),('queries.json',qs),('owners.json',owners),('directory.json',directory)]: (a.out/name).write_text(json.dumps(obj,ensure_ascii=False),encoding='utf8')
 np.savez_compressed(a.out/'vectors.npz',passage_vectors=x,query_vectors=y,passage_ids=np.array(ids),query_ids=np.array([q['id'] for q in qs]))
 meta={'mode':'rebuilt_candidate_not_frozen','dataset_revision':rev,'dataset_fingerprint':ds._fingerprint,'model_revision':model_rev,'seed':2026,'partition_seed':42,'shard_sizes':np.bincount(assign,minlength=8).tolist(),'device':a.device,'original_query_ids_verified':False}
 (a.out/'provenance.json').write_text(json.dumps(meta,indent=2));ref=json.loads((ROOT/'artifacts/r2/report.json').read_text())['hashes']; checks={n:hashlib.sha256((a.out/n).read_bytes()).hexdigest()==h for n,h in ref.items()};print(json.dumps({'frozen_hash_matches':checks,'note':'Never substitute rebuilt files for frozen inputs without verification.'},indent=2))
if __name__=='__main__':main()
