import sys, unittest, tempfile, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_r3 import analyze, CONDS, compute_em_f1
class TestR3(unittest.TestCase):
 def test_metrics(self):
  self.assertEqual(compute_em_f1('Yes','no'),(0.,0.))
  self.assertEqual(compute_em_f1('The city','city'),(1.,1.))
 def test_analysis(self):
  rows=[dict(query_id=str(i),condition=c,question_type='bridge',gold_count=2 if c!='no_rag' else 0,em=int(c!='no_rag'),f1=float(c!='no_rag')) for i in range(4) for c in CONDS]
  with tempfile.TemporaryDirectory() as p:
   analyze(rows,Path(p)); r=json.loads((Path(p)/'summary.json').read_text()); self.assertEqual(r['contrasts_pp_95ci']['gold_only_minus_no_rag']['em'],[100.,100.,100.])
if __name__=='__main__': unittest.main()
