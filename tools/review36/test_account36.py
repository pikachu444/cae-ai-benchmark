import unittest
from account36 import classify,local
from report36 import describe,official,D,rows
class Record(unittest.TestCase):
    def test_clock(self):
        self.assertIn('T02:39:15+09:00',local(1797961155.68))
    def test_gaps(self):
        def sample(t):return {'t':t,'power.draw':90,'clocks.sm':1860}
        self.assertFalse(classify(0,100,[],[sample(20)])['time_comparable'])
        data=list(map(sample,range(0,100,10)))
        self.assertFalse(classify(0,100,[[20,21]],data)['time_comparable'])
        self.assertTrue(classify(0,100,[],data)['time_comparable'])
    def test_sources(self):official()
    def test_curve(self):
        self.assertIn('27.60',describe())
        self.assertEqual(len(rows(D/'curves_all.csv')),160)
