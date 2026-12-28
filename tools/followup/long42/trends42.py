"""Live companion to the dated eight-run snapshot, preserving the two plot views."""
from dataset import *
from html import escape
def chart(trace,tail):
    start=20000 if tail else 0
    ticks=[start+i*(24000-start)//4 for i in range(5)]
    rows=[row for row in trace if row['step']>=start]
    x=lambda t:58+410*(t-start)/(24000-start)
    values=[v['relative_pct'] for v in rows]
    high=max(values);low=min(values)
    if high==low:high+=.005;low-=.005
    y=lambda v:20+114*(high-v)/(high-low)
    out=['<div class="'+('tail' if tail else 'full')+'"><svg viewBox="0 0 502 168" role="img" aria-label="검증 상대 L2 오차 추이">',
         f'<rect x="{x(22400):.2f}" y="12" width="{468-x(22400):.2f}" height="131" fill="#f0f2f5"/>']
    for v in (high,(high+low)/2,low):
        label=f'{v:.2f}' if high-low>=.03 else f'{v:.4g}'
        out.append(f'<path d="M58 {y(v):.2f}h410" stroke="#dbdfe2"/><text x="50" y="{y(v)+4:.2f}" text-anchor="end">{label}</text>')
    for k in ticks:out.append(f'<text x="{x(k):.2f}" y="161" text-anchor="middle">{k:,}</text>')
    path=' '.join(f"{x(v['step']):.2f},{y(v['relative_pct']):.2f}" for v in rows)
    out.append(f'<polyline fill="none" stroke="currentColor" stroke-width="2.1" points="{path}"/>')
    for v in rows:
        a=v['relative_pct'];step=v['step'];mm=v['rmse_mm']
        radius=4.5 if step==24000 else 2.5 if tail else 1.75
        out.append(f'<circle cx="{x(step):.2f}" cy="{y(a):.2f}" r="{radius}" fill="currentColor"><title>{step:,}회 · {a:.4f}% · {mm:.6g} mm</title></circle>')
    return ''.join(out)+'</svg></div>'
def make_trends(q,results,when,labels):
    sample=HERE/'trend-template.html'
    text=sample.read_text(encoding='utf8')
    n=len(results)
    count=sum(x['convergence']=='plateau_observed' for x in results.values())
    text=text.replace('@N@',str(n)).replace('@WHEN@',when.strftime('%Y. %m. %d. %H:%M'))
    body=[]
    for j in sorted([i for i in q if i['id'] in results],key=lambda item:(results[item['id']]['convergence']=='plateau_observed',item['ex'],item['model'])):
        v=results[j['id']]
        p=(folder(j)/'kaggle' if v.get('slug') else folder(j))/'result.json'
        assert sha(p)==v['result_sha256']
        r=read(p);trace=r['trace']
        assert r['id']==j['id'] and [k['step'] for k in trace]==list(range(200,24001,200))
        isflat=v['convergence']=='plateau_observed'
        cls='flat' if isflat else 'open'
        label='정체 관찰' if isflat else '정체 미관찰'
        title=escape(j['ex']+' · '+labels[j['model']])
        source='Kaggle T4' if v.get('slug') else ('노트북 · 기존 결과' if v['reused'] else '노트북')
        body.append(f'<article class="{cls}"><h2>{title}<span>{label}</span></h2>')
        a,b=[mean(t['relative_pct'] for t in trace[i:i+10]) for i in (100,110)]
        last=v['relative_pct']
        body.append(f'<dl><div><dt>20,200~22,000회 평균</dt><dd>{a:.3f}%</dd></div><div><dt>22,200~24,000회 평균</dt><dd>{b:.3f}%</dd></div><div><dt>24,000회 최종</dt><dd>{last:.3f}%</dd></div></dl>')
        body.extend([chart(trace,True),chart(trace,False)])
        best=min(trace,key=lambda x:x['relative_pct'])
        body.append(f"<p>최저 {best['relative_pct']:.3f}% ({best['step']:,}회)　·　최종 RMSE {v['rmse_mm']:.5g} mm　·　{source}</p></article>")
    assert len(body)==n*5
    text=text.replace('@FLAT@',str(count)).replace('@OPEN@',str(n-count)).replace('@PLOTS@',''.join(body))
    assert text.count('<article ')==n and text.count('<svg ')==2*n and text.count('<circle ')==141*n
    return text.encode()
