import zipfile,json,hashlib,sys,collections,argparse
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser(description='Offline R4 verification against R3 results and frozen inputs')
parser.add_argument('--r4',type=Path,required=True); parser.add_argument('--r3',type=Path,required=True); parser.add_argument('--inputs',type=Path,required=True); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
root=args.inputs; z=zipfile.ZipFile(args.r4); r3=zipfile.ZipFile(args.r3)
import metrics as ns_module
ns=vars(ns_module)
read=lambda p:json.loads(z.read(p)); meta=read('full/generation_provenance.json'); plan=read('full/context_plan.json'); rows=[json.loads(l) for l in z.read('full/predictions.jsonl').splitlines()]; report=read('full/summary.json'); key=lambda r:(r['query_id'],r['condition']); p={key(r):r for r in plan}; g={key(r):r for r in rows}; assert len(p)==len(g)==len(rows)==len(plan)==1800 and p.keys()==g.keys(); assert hashlib.sha256(z.read('full/context_plan.json')).hexdigest()==meta['plan_sha256']; assert hashlib.sha256((Path(__file__).parent/'run_r4.py').read_bytes()).hexdigest()==meta['source_sha256']; groups=collections.defaultdict(dict)
for k,r in g.items():
 assert all(r[a]==b for a,b in p[k].items()); assert r['prompt_tokens']==r['prompt_tokens_planned']; assert len(set(r['context_ids']))==len(r['context_ids'])==10; assert len(set(r['gold_ids'])&set(r['context_ids']))==r['gold_count']; assert np.allclose(ns['compute_em_f1'](r['prediction'],r['answer']),[r['em'],r['f1']]); groups[k[1]][k[0]]=r
ids=sorted(groups['gold_first']); assert len(ids)==300 and all(set(x)==set(ids) for x in groups.values())
for i in ids:
 a,b,c=[groups[k][i] for k in ['gold_first','gold_middle','gold_last']]; gold=a['gold_ids']; noise=a['context_ids'][2:]; assert a['context_ids']==gold+noise and b['context_ids']==noise[:4]+gold+noise[4:] and c['context_ids']==noise+gold; assert a['prompt_tokens']==b['prompt_tokens']==c['prompt_tokens']
for r in report['summary']:
 vals=list(groups[r['condition']].values()); assert r['n']==len(vals); assert all(np.isclose(r[m],np.mean([v[m] for v in vals])) for m in ['em','f1','prompt_tokens']); assert np.isclose(r['AS'],np.mean([v['gold_count']==2 for v in vals]))
for pair,ms in report['paired_pp_pointwise_95ci'].items():
 a,b=pair.split('_minus_');
 for m,v in ms.items(): assert np.allclose(v,ns['paired_bootstrap_ci']([groups[a][i][m] for i in ids],[groups[b][i][m] for i in ids]))
old={(r['query_id'],r['condition']):r for r in map(json.loads,r3.read('predictions.jsonl').splitlines())}; replay={}
for a,b in [('gold_first','gold_distractors'),('dense_fixed6','norm_fixed6')]:
 replay[a]={m:sum(groups[a][i][m]==old[i,b][m] for i in ids) for m in ['prediction','context_ids','em','f1']}
assert all(all(v==300 for v in d.values()) for d in replay.values()); graph=read('graph/graph_traces.json'); gr=read('graph/graph_report.json'); assert len(graph)==900; gg={key(r):r for r in graph}; assert len(gg)==900
owners=json.loads((root/'owners.json').read_text()); queries={q['id']:q for q in json.loads((root/'queries.json').read_text())}
for (i,c),r in gg.items():
 assert len(set(r['selected']))==6 and all(owners[x] in r['selected'] for x in r['retrieved']); m=ns['compute_query_retrieval_metrics'](r['retrieved'],set(queries[i]['gold_ids']),owners,set(r['selected'])); assert all(np.isclose(v,r[k]) for k,v in m.items());
 if c in groups: assert r['retrieved']==groups[c][i]['context_ids']
for c,ms in gr['summary'].items():
 for m,v in ms.items(): assert np.isclose(v,np.mean([gg[i,c][m] for i in ids]))
for c,ms in gr['paired_pp'].items():
 for m,v in ms.items(): assert np.allclose(v,ns['paired_bootstrap_ci']([gg[i,c][m] for i in ids],[gg[i,'dense_fixed6'][m] for i in ids]))
d=np.array([groups['gold_random_length_matched'][i]['prompt_tokens']-groups['gold_first'][i]['prompt_tokens'] for i in ids]); bal=dict(mean_signed_tokens=float(d.mean()),mean_absolute_tokens=float(abs(d).mean()),max_absolute_tokens=int(abs(d).max()),within_5_percent=float(np.mean([abs(x)<=.05*groups['gold_first'][i]['prompt_tokens'] for i,x in zip(ids,d)]))); assert all(np.isclose(v,report['length_balance'][k]) for k,v in bal.items())
result={'status':'PASS_OFFLINE','predictions':len(rows),'graph_records':len(graph),'replay_r3':replay,'summary':report,'graph':gr,'limitations':'No fresh model inference or tokenizer replay; metrics implementation from released source; no multiplicity adjustment.'}; print(json.dumps(result,indent=2)); args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(result,indent=2))
