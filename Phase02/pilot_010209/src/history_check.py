from metrics import *
import re
for label in ['D02A0','D02A6']:
 d=P('dyn')/label
 target=label+'H';out=P('sensitivity')/target
 text=(d/(label+'.k')).read_text().replace(label,target)
 text,n=re.subn(r'(\*DATABASE_(?:GLSTAT|MATSUM|NODOUT)\n\s*)0\.05\b',r'\g<1>0.005',text)
 assert n==3,n
 r=load(d/(label+'.json'));r['run_id']=r['params']['run_id']=target;r['history_ms']=.005
 out.mkdir(parents=True,exist_ok=False)
 (out/(target+'.k')).write_text(text)
 write(out/(target+'.json'),r)
