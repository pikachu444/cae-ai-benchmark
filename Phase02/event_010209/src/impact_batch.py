from extended import *
from coast import stage
import traceback,csv
orig=here.parent/'reliability_010209'
def continue_until_free(k):
 for i in range(1,7):
  folder='part'+str(i);d=here/folder/k
  if not (d/'hist.npy').is_file():
   print(time.ctime(),'BEGIN',k,i,flush=True)
   n0=21 if k[2]=='2' else (40 if k[3]=='B' else 49)
   if i==1:extend(k,folder,str(n0))
   else:stage(k,str(n0+(i-1)*12),'part'+str(i-1),folder,i)
  s=json.loads((d/'summary.json').read_text());a=np.load(d/'hist.npy')
  assert len(a)==s['cycles'] and s['added']<1e-6
  c=a[abs(a[:,3])*s['mass']>1.e-6,0]
  quiet=a[-1,0]-(c[-1]if len(c) else a[0,0])
  print(time.ctime(),k,'window',a[-1,0],'speed',a[-1,2],'quiet',quiet,flush=True)
  if a[-1,2]>0 and quiet>=1:
   print('RELEASE',k,i,flush=True);return
 raise ValueError('contact still present')
if __name__=='__main__':
 labels=[q['label']for q in csv.DictReader(open('../pilot_010209/dyn/manifest.csv')) if 1<=int(q['pair'])<=5]
 assert len(set(labels))==20 and all(not (orig/'nominal'/k).exists() and not(orig/'long'/k).exists()for k in labels)
 for v in sys.argv[1:] or labels:
  assert v in labels
  try:continue_until_free(v)
  except Exception:print('HOLD',v,flush=True);traceback.print_exc()
