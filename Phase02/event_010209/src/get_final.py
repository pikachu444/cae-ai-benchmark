from recover import *
if __name__=='__main__':
 k='D01B5'
 assert 'part10' in which(k)
 if not done(k):recover(k)
 save('events',[get(P('dyn')/r['label']/'qc.json')for r in rows if done(r['label'])])
 assert all(done(r['label'])for r in rows)
