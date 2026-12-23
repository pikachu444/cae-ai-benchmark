import unittest
from build36 import sources,source,HERE,sha,PIN,RULE,ROOT
class Launch(unittest.TestCase):
    def test_worker(self):
        for n,t in sources().items():compile(t,n,'exec')
        code=sources()['gpu36.py']
        for flag in ('"worker.lock"', 'expired()', 'Meter(work)', 'save("rolling")','read(CLOCK)','10560','trial.update(step + 1)','gpu36.py','spec["role"] == "comparison"',"atomic(work/'initial.json',checks)"):
            self.assertIn(flag,code)
        self.assertNotIn('runner16.materialize(',code)
        self.assertNotIn('approved25-',code)
    def test_anchors(self):
        self.assertEqual(PIN,sha(RULE))
        for e in ('E09','E07'):
            k,b=source(e)
            self.assertEqual(b['jobs'][k]['seed'],41)
            self.assertEqual(sha(HERE.parent/'review16/shell16.py'),b['files']['package/src/shell16.py'])
            self.assertEqual(sha(ROOT/'serial29.py'),b['files']['serial29.py'])
