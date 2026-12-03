import argparse, csv, hashlib, json, platform, sys
from pathlib import Path
from collections import Counter
import numpy as np
from metrics import compute_em_f1

ROOT=Path(__file__).resolve().parents[1]
POLICIES=('broadcast','norm_fixed6','norm_sm')
CONDS=('no_rag','gold_only','gold_distractors',*POLICIES)
MODEL='Qwen/Qwen2.5-1.5B-Instruct'
SYSTEM='Answer the multi-hop question concisely using only the provided context paragraphs. Output only the short answer phrase without explanation.'
NO_SYSTEM='Answer the multi-hop question concisely using your own knowledge. Output only the short answer phrase without explanation.'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
def prepare(inputs,traces):
    report=read(traces.parent/'report.json')
    for n,h in report['hashes'].items():
        if sha(inputs/n)!=h: raise ValueError('R2 input hash mismatch: '+n)
    ps=read(inputs/'passages.json'); qs=read(inputs/'queries.json'); owners=read(inputs/'owners.json'); texts={p['chunk_id']:p['text'] for p in ps}
    assert len(ps)==len(texts)==8819 and len(qs)==len({q['id'] for q in qs})==300
    assert set(owners)==set(texts)
    rows=list(csv.DictReader(traces.open(encoding='utf-8'))); lookup={}; qmap={q['id']:q for q in qs}
    for r in rows:
        key=(r['query_id'],r['policy']); assert key not in lookup and key[0] in qmap
        ids=json.loads(r['retrieved']); selected=json.loads(r['selected']); gold=set(qmap[key[0]]['gold_ids'])
        assert len(ids)==len(set(ids))==10 and set(ids)<=set(texts) and gold<=set(texts)
        assert all(owners[i] in selected for i in ids)
        assert abs(len(gold&set(ids))/len(gold)-float(r['recall_at_k']))<1e-8
        assert int(gold<=set(ids))==float(r['all_support_at_k'])
        lookup[key]=(ids,r)
    assert len(rows)==2400 and all((q['id'],p) in lookup for q in qs for p in POLICIES)
    jobs=[]
    for q in qs:
        qid=q['id']; gold=sorted(q['gold_ids']); assert len(gold)==2
        broadcast=lookup[qid,'broadcast'][0]
        # Gold first, then eight non-gold broadcast results; explicit oracle condition.
        contexts={'no_rag':[],'gold_only':gold,'gold_distractors':gold+[i for i in broadcast if i not in gold][:8]}
        contexts.update({p:lookup[qid,p][0] for p in POLICIES})
        for cond in CONDS:
            ids=contexts[cond]; r=lookup[qid,cond][1] if cond in POLICIES else None
            jobs.append(dict(query_id=qid,condition=cond,question=q['query'],answer=q['answer'],question_type=q['type'],context_ids=ids,gold_ids=gold,gold_count=len(set(ids)&set(gold)),owner_coverage=float(r['owner_cov_u']) if r else None))
    return jobs,texts

def analyze(rows,out):
    groups={c:{r['query_id']:r for r in rows if r['condition']==c} for c in CONDS}; ids=sorted(groups[CONDS[0]])
    assert ids and all(set(g)==set(ids) for g in groups.values())
    summary=[]; strata=[]; failure=[]
    for c,g in groups.items():
        vals=list(g.values()); summary.append(dict(condition=c,n=len(vals),EM=np.mean([r['em'] for r in vals]),F1=np.mean([r['f1'] for r in vals]),AS=np.mean([r['gold_count']==2 for r in vals])))
        for typ in sorted({r['question_type'] for r in vals}):
            for gc in range(3):
                sub=[r for r in vals if r['question_type']==typ and r['gold_count']==gc]
                if sub: strata.append(dict(condition=c,type=typ,gold_count=gc,n=len(sub),EM=float(np.mean([r['em'] for r in sub])),F1=float(np.mean([r['f1'] for r in sub]))))
        if c in POLICIES:
            for r in vals:
                if r['em']==1: label='correct'
                elif groups['gold_only'][r['query_id']]['em']==0: label='gold_only_also_wrong'
                elif r['gold_count']<2: label='gold_only_correct_missing_evidence'
                else: label='gold_only_correct_full_evidence_retrieved'
                failure.append(dict(condition=c,query_id=r['query_id'],category=label))
    rng=np.random.default_rng(2026); ix=rng.integers(0,len(ids),(2000,len(ids))); contrasts={}
    for a,b in [('gold_only','no_rag'),('gold_distractors','gold_only'),('broadcast','gold_only'),('norm_sm','norm_fixed6')]:
        contrasts[a+'_minus_'+b]={}
        for m in ['em','f1']:
            d=np.array([groups[a][i][m]-groups[b][i][m] for i in ids])*100; ci=np.quantile(d[ix].mean(1),[.025,.975]); contrasts[a+'_minus_'+b][m]=[float(d.mean()),*ci.tolist()]
    dump(out/'summary.json',{'summary':summary,'contrasts_pp_95ci':contrasts,'strata':strata,'failure_counts':{c:dict(Counter(r['category'] for r in failure if r['condition']==c)) for c in POLICIES}})
    for name,data in [('summary.csv',summary),('failure_analysis.csv',failure),('strata.csv',strata)]:
        if data:
            with (out/name).open('w',newline='',encoding='utf-8') as f: w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--inputs',type=Path,required=True); p.add_argument('--traces',type=Path,default=ROOT/'artifacts/r2/query_traces.csv'); p.add_argument('--out',type=Path,required=True); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--limit',type=int,default=300); p.add_argument('--revision'); a=p.parse_args(); assert 1<=a.limit<=300
    jobs,texts=prepare(a.inputs,a.traces); a.out.mkdir(parents=True,exist_ok=True)
    jobs=jobs[:a.limit*len(CONDS)]
    dump(a.out/'context_plan.json',jobs)
    print('Validated jobs:',len(jobs),flush=True)
    if a.prepare_only: return
    import torch, transformers
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer, AutoModelForCausalLM
    revision=a.revision or HfApi().model_info(MODEL).sha
    device='cuda' if torch.cuda.is_available() else 'cpu'; dtype=torch.float16 if device=='cuda' else torch.float32
    tok=AutoTokenizer.from_pretrained(MODEL,revision=revision); model=AutoModelForCausalLM.from_pretrained(MODEL,revision=revision,torch_dtype=dtype).to(device).eval()
    meta=dict(model=MODEL,revision=revision,device=device,dtype=str(dtype),torch=torch.__version__,transformers=transformers.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,limit=a.limit,seed=2026,decode='greedy',max_new_tokens=48,plan_sha256=sha(a.out/'context_plan.json'),source_sha256=sha(Path(__file__)),status='FULL' if a.limit==300 else 'SMOKE_ONLY')
    mp=a.out/'generation_provenance.json'; fp=a.out/'predictions.jsonl'
    if fp.exists() and (not mp.exists() or read(mp)!=meta): raise RuntimeError('Resume metadata mismatch; use fresh output directory')
    dump(mp,meta); torch.manual_seed(2026)
    rows=[json.loads(l) for l in fp.read_text().splitlines()] if fp.exists() else []; done={(r['query_id'],r['condition']) for r in rows}; assert len(done)==len(rows)
    assert done<={(j['query_id'],j['condition']) for j in jobs}
    with fp.open('a',encoding='utf-8') as f:
        for j in jobs:
            if (j['query_id'],j['condition']) in done: continue
            context='\n\n'.join(f'[{i+1}] {texts[c]}' for i,c in enumerate(j['context_ids']))
            user=f'Context:\n{context}\n\nQuestion: {j["question"]}\nAnswer:' if context else f'Question: {j["question"]}\nAnswer:'
            messages=[{'role':'system','content':SYSTEM if context else NO_SYSTEM},{'role':'user','content':user}]
            prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True); inp=tok(prompt,return_tensors='pt',add_special_tokens=False).to(device); n=inp.input_ids.shape[1]
            if n+48>model.config.max_position_embeddings: raise ValueError('Prompt exceeds model context; no silent truncation')
            with torch.inference_mode(): pred=model.generate(**inp,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id)
            answer=tok.decode(pred[0,n:],skip_special_tokens=True).strip(); em,f1=compute_em_f1(answer,j['answer']); r={**j,'prediction':answer,'em':em,'f1':f1,'prompt_tokens':n}; f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush(); rows.append(r)
            if len(rows)%30==0: print(len(rows),'/',len(jobs),flush=True)
    assert len(rows)==len(jobs); analyze(rows,a.out)
if __name__=='__main__': main()
