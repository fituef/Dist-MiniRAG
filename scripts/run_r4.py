"""R4: frozen-input graph ablation and paired context interventions. No tuning on evaluation labels."""
import argparse,csv,json,hashlib,sys,platform,random
from pathlib import Path
import numpy as np
from run_r3 import prepare,read,dump,sha,MODEL,SYSTEM
from metrics import compute_em_f1,compute_query_retrieval_metrics,paired_bootstrap_ci
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from dist_minirag.entities import extract_entities,compute_hub_entities
from dist_minirag.local_index import LocalShardIndex,global_max_score_fusion,_HAS_FAISS
REV='989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
CONDS=('gold_first','gold_middle','gold_last','gold_random_length_matched','dense_fixed6','graph_unpruned_fixed6')
def writecsv(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def graph(inputs,out):
    jobs,texts=prepare(inputs,ROOT/'artifacts/r2/query_traces.csv'); qs=read(inputs/'queries.json'); ps=read(inputs/'passages.json'); owners=read(inputs/'owners.json')
    with np.load(inputs/'vectors.npz',allow_pickle=False) as z:
        x=z['passage_vectors'];y=z['query_vectors'];assert list(z['passage_ids'])==[p['chunk_id'] for p in ps];assert list(z['query_ids'])==[q['id'] for q in qs]
    pe={p['chunk_id']:extract_entities(p['text']) for p in ps}; hubs=compute_hub_entities(pe,95); a=np.array([owners[p['chunk_id']] for p in ps]); workers=[]
    for m in range(8):
        ix=np.flatnonzero(a==m);workers.append(LocalShardIndex(m,[ps[i] for i in ix],x[ix],pe,hubs))
    traces={r['query_id']:r for r in csv.DictReader((ROOT/'artifacts/r2/query_traces.csv').open()) if r['policy']=='norm_fixed6'}
    rows=[]; matches=0
    for i,q in enumerate(qs):
        selected=json.loads(traces[q['id']]['selected']);gold=set(q['gold_ids']);assert len(selected)==6
        for condition,use,prune in (('dense_fixed6',False,True),('graph_fixed6',True,True),('graph_unpruned_fixed6',True,False)):
            local=[workers[m].search(y[i],q['entities'],top_k=10,use_graph=use,b1=.02,b2=.01,prune_hubs=prune) for m in selected];ids=[h.chunk_id for h in global_max_score_fusion(local,10)]
            if not use: matches+=int(ids==json.loads(traces[q['id']]['retrieved']))
            rows.append(dict(query_id=q['id'],condition=condition,selected=selected,retrieved=ids,fanout=len(selected),returned_candidates=sum(map(len,local)),payload_text_bytes=sum(len(h.text.encode()) for hits in local for h in hits),**compute_query_retrieval_metrics(ids,gold,owners,set(selected))))
    out.mkdir(parents=True,exist_ok=True);dump(out/'graph_traces.json',rows);writecsv(out/'graph_traces.csv',rows)
    metrics=['recall_at_k','all_support_at_k','mrr','owner_cov_u']; groups={c:{r['query_id']:r for r in rows if r['condition']==c} for c in ('dense_fixed6','graph_fixed6','graph_unpruned_fixed6')};ids=sorted(groups['dense_fixed6'])
    report={'backend':'faiss' if _HAS_FAISS else 'numpy','r2_ordered_top10_matches':matches,'n':len(qs),'hub_count':len(hubs),'active_queries_after_pruning':sum(bool(set(q['entities'])-hubs) for q in qs),'active_queries_before_pruning':sum(bool(q['entities']) for q in qs),'changed_order':{c:sum(g[i]['retrieved']!=groups['dense_fixed6'][i]['retrieved'] for i in ids) for c,g in groups.items()},'b1':.02,'b2':.01,'summary':{c:{m:float(np.mean([r[m] for r in g.values()])) for m in metrics} for c,g in groups.items()},'paired_pp':{c:{m:paired_bootstrap_ci([groups[c][i][m] for i in ids],[groups['dense_fixed6'][i][m] for i in ids]) for m in metrics} for c in ('graph_fixed6','graph_unpruned_fixed6')},'note':'Same frozen shard selections and local/global K; not matched compute cost. No latency claim.'};dump(out/'graph_report.json',report);print(json.dumps(report,indent=2));return jobs,texts,rows

def prompt(tok,j,texts):
    context='\n\n'.join(f'[{i+1}] {texts[c]}' for i,c in enumerate(j['context_ids']))
    return tok.apply_chat_template([{'role':'system','content':SYSTEM},{'role':'user','content':f'Context:\n{context}\n\nQuestion: {j["question"]}\nAnswer:'}],tokenize=False,add_generation_prompt=True)
def plan(jobs,texts,graphrows,tok,limit):
    # Match each retrieved non-gold paragraph to a random corpus paragraph of similar tokenizer length.
    # Random candidate sampling is seeded by query ID; no answer text or gold content used in ranking.
    ids=sorted(texts);lens={}
    for start in range(0,len(ids),128):
        batch=ids[start:start+128]; lengths=tok([texts[i] for i in batch],add_special_tokens=False,return_length=True)['length'];lens.update(zip(batch,lengths))
    gl={(r['query_id'],r['condition']):r['retrieved'] for r in graphrows}; result=[]
    for j in [j for j in jobs if j['condition']=='gold_distractors'][:limit]:
        gold=j['gold_ids']; noise=[i for i in j['context_ids'] if i not in gold];assert len(noise)==8
        rng=random.Random(int(hashlib.sha256(('2026:'+j['query_id']).encode()).hexdigest(),16));pool=[i for i in ids if i not in set(gold+noise)];sample=rng.sample(pool,min(512,len(pool)));random_noise=[]
        for i in noise:
            best=min(sample,key=lambda k:abs(lens[k]-lens[i]));sample.remove(best);random_noise.append(best)
        variants={'gold_first':gold+noise,'gold_middle':noise[:4]+gold+noise[4:],'gold_last':noise+gold,'gold_random_length_matched':gold+random_noise,**{c:gl[j['query_id'],c] for c in ('dense_fixed6','graph_unpruned_fixed6')}}
        for c in CONDS:
            context=variants[c];r={**j,'condition':c,'context_ids':context,'gold_count':len(set(context)&set(gold)),'owner_coverage':None};r['prompt_tokens_planned']=len(tok(prompt(tok,r,texts),add_special_tokens=False)['input_ids']);result.append(r)
    return result

def analyze(rows,out):
    groups={c:{r['query_id']:r for r in rows if r['condition']==c} for c in CONDS};ids=sorted(groups[CONDS[0]]);assert ids and all(set(g)==set(ids) for g in groups.values());assert len(rows)==len(ids)*len(CONDS)
    summary=[dict(condition=c,n=len(ids),**{m:float(np.mean([r[m] for r in g.values()])) for m in ('em','f1','prompt_tokens')},AS=float(np.mean([r['gold_count']==2 for r in g.values()]))) for c,g in groups.items()];writecsv(out/'summary.csv',summary)
    pairs=[('gold_middle','gold_first'),('gold_last','gold_first'),('gold_random_length_matched','gold_first'),('graph_unpruned_fixed6','dense_fixed6')];contrasts={}
    for a,b in pairs:
        contrasts[a+'_minus_'+b]={m:paired_bootstrap_ci([groups[a][i][m] for i in ids],[groups[b][i][m] for i in ids]) for m in ('em','f1')}
    delta=np.array([groups['gold_random_length_matched'][i]['prompt_tokens']-groups['gold_first'][i]['prompt_tokens'] for i in ids]);dump(out/'summary.json',{'summary':summary,'paired_pp_pointwise_95ci':contrasts,'length_balance':{'mean_signed_tokens':float(delta.mean()),'mean_absolute_tokens':float(abs(delta).mean()),'max_absolute_tokens':int(abs(delta).max()),'within_5_percent':float(np.mean([abs(d)<=.05*groups['gold_first'][i]['prompt_tokens'] for i,d in zip(ids,delta)]))},'note':'Random non-gold may still be relevant; matching is approximate; pointwise intervals not multiplicity-adjusted.'})

def main():
    p=argparse.ArgumentParser();p.add_argument('--inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--graph-only',action='store_true');p.add_argument('--limit',type=int,default=300);a=p.parse_args();assert 1<=a.limit<=300
    jobs,texts,gr=graph(a.inputs,a.out)
    if a.graph_only:return
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV);planrows=plan(jobs,texts,gr,tok,a.limit);dump(a.out/'context_plan.json',planrows)
    device='cuda' if torch.cuda.is_available() else 'cpu';dtype=torch.float16 if device=='cuda' else torch.float32
    meta={'model':MODEL,'revision':REV,'device':device,'dtype':str(dtype),'torch':torch.__version__,'transformers':transformers.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None,'limit':a.limit,'seed':2026,'decode':'greedy','max_new_tokens':48,'plan_sha256':sha(a.out/'context_plan.json'),'source_sha256':sha(Path(__file__)),'status':'FULL' if a.limit==300 else 'SMOKE_ONLY'};mp=a.out/'generation_provenance.json';fp=a.out/'predictions.jsonl'
    if fp.exists() and (not mp.exists() or read(mp)!=meta):raise RuntimeError('Resume mismatch; use a new output folder')
    dump(mp,meta);rows=[json.loads(l) for l in fp.read_text().splitlines()] if fp.exists() else [];done={(r['query_id'],r['condition']) for r in rows};assert len(done)==len(rows) and done<={(j['query_id'],j['condition']) for j in planrows}
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,torch_dtype=dtype).to(device).eval();torch.manual_seed(2026)
    with fp.open('a',encoding='utf8') as f:
        for j in planrows:
            if (j['query_id'],j['condition']) in done:continue
            inp=tok(prompt(tok,j,texts),return_tensors='pt',add_special_tokens=False).to(device);n=inp.input_ids.shape[1];assert n==j['prompt_tokens_planned']
            if n+48>model.config.max_position_embeddings:raise ValueError('Context exceeds limit; no truncation')
            with torch.inference_mode(): pred=model.generate(**inp,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id)
            answer=tok.decode(pred[0,n:],skip_special_tokens=True).strip();em,f1=compute_em_f1(answer,j['answer']);r={**j,'prediction':answer,'em':em,'f1':f1,'prompt_tokens':n};f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();rows.append(r)
            if len(rows)%30==0:print(len(rows),'/',len(planrows),flush=True)
    analyze(rows,a.out)
if __name__=='__main__':main()
