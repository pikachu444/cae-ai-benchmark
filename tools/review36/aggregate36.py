"""Pool squared field moments only within like splits. Retain the design macro mean separately."""
import math,statistics
from context import rows, V, rd, sha, table

ROOT=V/'out/review36'
EX=('E09','E07','E08','E10')
def summarize(items):
    def total(k):
        return math.fsum(float(v[k]) for v in items)
    d=total('ref')
    n=total('n')
    err=total('sse')
    assert d>0 and n>0 and err>0
    return dict(pooled_pct=100*math.sqrt(err/d),rmse=math.sqrt(err/n),
                rms_true=math.sqrt(d/n),amp=math.sqrt(total('est')/d),
                z_frac=total('sse_z')/err, sse=err, ref=d)
def detail(ex):
    data=rows(ROOT/'signal'/(ex+'.csv'))
    body=[v for v in data if v['body']=='1']
    def fraction(rows,key):return sum(float(r[key]) for r in rows)
    result=[]
    for axis in ('ms','part'):
        for level in sorted({int(r[axis]) for r in body}):
            subset=[r for r in body if int(r[axis])==level]
            result.append(dict(ex=ex,axis=axis,level=level,share=fraction(subset,'sse')/fraction(body,'sse'),**summarize(subset)))
    return result,dict(ex=ex,other_norm=1-fraction(body,'norm_sse')/fraction(data,'norm_sse'),**summarize(body))
def complete(ex):
    path=ROOT/ex
    report=rd(path/'done.json')
    assert all(sha(path/key)==digest for key,digest in report['files'].items())
    out=[]
    for split in ['train','val']:
        cases=rows(path/(split+'.csv'))
        assert len(cases)==rd(ROOT/'signal'/(ex+'.json'))[split]
        out.append(dict(ex=ex,split=split,count=len(cases),relative_pct=statistics.mean(float(v['relative_pct']) for v in cases),mm=statistics.mean(float(v['mm']) for v in cases),delta=report['delta'] if split=='val' else None,**summarize(cases)))
    assert abs(out[1]['rmse']-detail(ex)[1]['rmse'])<1e-7
    return out
if __name__=='__main__':
    cells,totals,summary,curves=[],[],[],[]
    for ex in EX:
        levels,total=detail(ex)
        cells.extend(levels)
        totals.append(total)
        if (ROOT/ex/'done.json').is_file():
            summary.extend(complete(ex))
            curves.extend(dict(ex=ex,**r) for r in rows(ROOT/ex/'trace.csv'))
    table(ROOT/'val_groups.csv',cells)
    table(ROOT/'val_pool.csv',totals)
    if summary:
        table(ROOT/'replay.csv',summary)
        table(ROOT/'curves.csv',curves)
