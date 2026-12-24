from gener import *
import csv
groups=[(10,1,0,'train'),(8,.92,-1,'train'),(12,1.08,-1,'train'),(12,.92,1,'train'),(8,1.08,1,'train'),(10.75,.965,0,'validation'),(9.25,1.035,-1,'test')]
rows=[dict(label=f'D{k}{a}{i}',example=k,layout=a,pair=i,speed=v,gauge=g,design=des if a=='B' or k=='02' else 0,split=s)for i,(v,g,des,s)in enumerate(groups)for k in ['01','02'] for a in 'AB']
with open('dyn/manifest.csv','x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows[4:]:
 try:build(r['example'],r['label'],r['layout'],r['speed'],r['gauge'],r['design'])
 except Exception as e:print('ERROR',r['label'],repr(e),flush=True)
