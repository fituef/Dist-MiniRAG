import os,sys,json,asyncio,subprocess,time,random,hashlib,platform
from pathlib import Path
from dataclasses import asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dist_minirag.partitioner import assign_hash_shards,summarize_partition
from dist_minirag.entities import extract_entities
from dist_minirag.grpc_coordinator import AsyncGrpcCoordinator
from run_grpc_benchmark import wait_for_port
from dist_minirag.local_index import _HAS_FAISS
import grpc
p=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
read=lambda n:json.loads((p/n).read_text());chunks=read('passages.json');qs=read('queries.json');owners=read('owners.json');v=np.load(p/'vectors.npz');x=v['passage_vectors'];y=v['query_vectors'];ids=[c['chunk_id'] for c in chunks];assert ids==v['passage_ids'].tolist();assert [q['id'] for q in qs]==v['query_ids'].tolist();assert len(qs)==300 and len(ids)==8819
ents={c['chunk_id']:extract_entities(c['text']) for c in chunks};a=np.array([owners[i] for i in ids]);h=assign_hash_shards(ids,8)
meta={'status':'NEW_REBUILT_STAGE_V_DIAGNOSTIC_NOT_ORIGINAL_STAGE_I_III','python':sys.version,'platform':platform.platform(),'cpu_count':os.cpu_count(),'cpu_affinity':len(os.sched_getaffinity(0)),'grpc':grpc.__version__,'numpy':np.__version__,'backend':'FAISS' if _HAS_FAISS else 'NumPy exact','query_count':len(qs),'passage_count':len(ids),'clients':16,'delay_ms':30,'runs_per_policy':3,'hashes':{n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ['passages.json','queries.json','owners.json','directory.json','vectors.npz','provenance.json']},'pair_cut':[asdict(summarize_partition(ids,b,ents,8,n)) for n,b in [('hash',h),('semantic_frozen',a)]]}
meta['resume_supported']=True
(out/'metadata.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2),flush=True)
base=52180;runtime=out/'runtime';runtime.mkdir(exist_ok=True);(runtime/'directory.json').write_text(json.dumps(read('directory.json')))
for m in range(8):
 d=runtime/f'worker_{m}';d.mkdir(exist_ok=True);ix=np.flatnonzero(a==m);np.save(d/'embeddings.npy',x[ix]);cc=[chunks[i] for i in ix];(d/'shard_meta.json').write_text(json.dumps({'worker_id':m,'chunks':cc,'passage_entities':{c['chunk_id']:ents[c['chunk_id']] for c in cc}}))
async def run(policy,rep,limit=300):
 coord=AsyncGrpcCoordinator(str(runtime/'directory.json'),base_port=base);queue=asyncio.Queue();[queue.put_nowait(i) for i in range(limit)];rows=[]
 async def loop():
  while not queue.empty():
   i=queue.get_nowait();q=qs[i];r=await coord.query(q['id'],q['query'],y[i],policy=policy,fixed_k=5,delay_ms=30);gold=set(q['gold_ids']);hits={z.chunk_id for z in r['passages']};rows.append({'query_id':q['id'],'policy':policy,'run':rep,'latency_ms':r['latency_ms'],'proto_kib':r['proto_kib'],'fanout':r['fanout'],'recall':len(gold&hits)/len(gold),'all_support':int(gold<=hits)})
 t=time.perf_counter();await asyncio.gather(*(loop() for _ in range(16)));wall=time.perf_counter()-t
 return {'policy':policy,'run':rep,'n':len(rows),'qps':len(rows)/wall,'mean_ms':float(np.mean([r['latency_ms'] for r in rows])),'p95_ms':float(np.percentile([r['latency_ms'] for r in rows],95)),'mean_proto_kib':float(np.mean([r['proto_kib'] for r in rows])),'mean_fanout':float(np.mean([r['fanout'] for r in rows])),'recall_pct':100*float(np.mean([r['recall'] for r in rows])),'as_pct':100*float(np.mean([r['all_support'] for r in rows]))},rows
procs=[];results=json.loads((out/'runs.json').read_text()) if (out/'runs.json').exists() else [];traces=json.loads((out/'traces.json').read_text()) if (out/'traces.json').exists() else [];assert len(traces)==300*len(results)
try:
 for m in range(8):procs.append(subprocess.Popen([sys.executable,'-m','dist_minirag.grpc_worker','--shard_dir',str(runtime/f'worker_{m}'),'--port',str(base+m)],env={**os.environ,'PYTHONPATH':str(ROOT/'src'),'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}))
 for m in range(8):wait_for_port(base+m)
 for policy in ['broadcast','fixed']:asyncio.run(run(policy,-1,32))
 order=[(p,r) for p in ['broadcast','fixed'] for r in range(3)];random.Random(2026).shuffle(order)
 for policy,r in order:
  if any(z['policy']==policy and z['run']==r for z in results):continue
  s,rr=asyncio.run(run(policy,r));results.append(s);traces.extend(rr);print(s,flush=True);(out/'runs.json').write_text(json.dumps(results,indent=2));(out/'traces.json').write_text(json.dumps(traces))
 summary={p:{k:float(np.mean([r[k] for r in results if r['policy']==p])) for k in ['qps','mean_ms','p95_ms','mean_proto_kib','mean_fanout','recall_pct','as_pct']} for p in ['broadcast','fixed']};(out/'summary.json').write_text(json.dumps(summary,indent=2))
finally:
 for p in procs:p.terminate()
 for p in procs:p.wait(timeout=10)
