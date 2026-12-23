import unittest
from policy36 import decide,key,TASKS,LIMIT,GEO,SETS

def rows():
    return [dict(ex=e,seed=s,arm=a,initial='hash',run_id=f'{e}{s}{a}',model=GEO,rate=5e-5,updates=8000,batch=1,
        data='original',order=str(s),cases=e,zero=100,train_mean=80,matched_mean=24,case_pct=20 if a=='original' else 19)
        for e in SETS for s in [41,42] for a in ['original','rms']]

class TestPolicy(unittest.TestCase):
    def test_one_comparison(self):
        self.assertEqual(len(set(key(*t) for t in TASKS)),6)
        self.assertLess(LIMIT,3*3600)
        with self.assertRaises(AssertionError):
            key('E09',41,'original')
    def test_complete(self):
        self.assertEqual(decide(rows())['decision'],'adopt')
        with self.assertRaises(AssertionError):
            decide(rows()[:-1])
    def test_two_examples_and_two_seeds(self):
        for i in (1,3,5,7):
            r=rows()
            r[i]['case_pct']=19.000002
            self.assertEqual(decide(r)['decision'],'retain')
    def test_baseline(self):
        r=rows()
        r[0]['matched_mean']=r[1]['matched_mean']=19
        self.assertEqual(decide(r)['decision'],'retain')
    def test_control(self):
        for k in ('initial','cases','order','rate','updates','data','run_id'):
            r=rows()
            r[3][k]='incorrect' if k!='run_id' else r[2][k]
            with self.assertRaises(AssertionError):decide(r)
