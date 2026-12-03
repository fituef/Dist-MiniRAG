import sys,unittest,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_r4 import plan,analyze,CONDS
class TokenizerStub:
 def __call__(self,t,**kw):
  if isinstance(t,list):return {'length':[len(x.split()) for x in t]}
  return {'input_ids':t.split()}
 def apply_chat_template(self,m,**kw):return ' '.join(x['content'] for x in m)
class TestR4(unittest.TestCase):
 def test_context_interventions(self):
  texts={str(i):'word '*((i%8)+1) for i in range(30)};j=dict(query_id='q',condition='gold_distractors',gold_ids=['0','1'],context_ids=list(map(str,range(10))),question='question',answer='answer');g=[dict(query_id='q',condition=c,retrieved=j['context_ids']) for c in ('dense_fixed6','graph_unpruned_fixed6')];r=plan([j],texts,g,TokenizerStub(),1);d={x['condition']:x for x in r};self.assertEqual(len(r),6)
  for c in ('gold_first','gold_middle','gold_last'):self.assertEqual(set(d[c]['context_ids']),set(j['context_ids']))
  self.assertEqual(d['gold_middle']['context_ids'][4:6],['0','1']);self.assertEqual(d['gold_last']['context_ids'][-2:],['0','1']);self.assertEqual(set(d['gold_random_length_matched']['context_ids'])&set(j['context_ids']),{'0','1'});self.assertEqual(r,plan([j],texts,g,TokenizerStub(),1))
 def test_paired_analysis(self):
  rows=[dict(query_id=str(i),condition=c,em=1.,f1=1.,prompt_tokens=100,gold_count=2) for i in range(5) for c in CONDS]
  with tempfile.TemporaryDirectory() as d:
   analyze(rows,Path(d));v=json.loads((Path(d)/'summary.json').read_text());self.assertEqual(v['length_balance']['mean_absolute_tokens'],0);self.assertTrue(all(x['f1']==[0.,0.,0.] for x in v['paired_pp_pointwise_95ci'].values()))
