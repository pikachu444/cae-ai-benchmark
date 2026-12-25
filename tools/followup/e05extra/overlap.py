import csv,json,numpy as np
N=["thickness","taper_ratio","groove_depth","groove_position","friction"]
R=np.array([(1.2,2),(.8,1),(1,3),(12,36),(.1,.3)])
new=[json.loads(r["params"]) for r in csv.DictReader(open("extra_e05_index.csv"))]
for p in new: print(p["run_id"],[p[n] for n in N])
X=(np.array([[p[n] for n in N] for p in new])-R[:,0])/np.ptp(R,axis=1)
for s in ("train","val","test","ood"):
    Y=[json.loads(r["params"]) for r in csv.DictReader(open("../v2/conf/index.csv",encoding="utf-8-sig")) if r["example"].startswith("E05") and r["split"]==s]
    Y=(np.array([[p[n] for n in N] for p in Y])-R[:,0])/np.ptp(R,axis=1)
    d=np.linalg.norm(X[:,None]-Y[None],axis=2); print(s,len(Y),"closest",d.min().round(3))
