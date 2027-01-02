"""Is a received batch of joint runs complete and sound?  python3 check62.py JOBS BATCH_FOLDER...

Validation designs only. Exit code 0 only if every planned run finished with finite errors, and its displacement error is at most
twice that of the displacement-only run of the same model and example. A failure stops the queue for a person to look at.
"""
import json, math, sys, zipfile
from pathlib import Path

jobs = Path(sys.argv[1]); old = {}
for l in jobs.read_text().split('\n'):
    if l.strip():
        n, run, *_ , ex = l.split(); r = json.loads((jobs.parent/run/'result.json').read_text()); old[ex, r['spec']['model']] = r
bad = 0
for b in map(Path, sys.argv[2:]):
    plan = json.loads(zipfile.ZipFile(b/'payload.zip').read('plan.json'))
    for name, j in plan['jobs'].items():
        p = b/'received'/name/'result.json'; why = []
        if not p.exists(): print('REVIEW', name, 'no result'); bad += 1; continue
        r = json.loads(p.read_text()); a = r['after']; o = old[j['ex'], j['model']]
        v, e = a['von_mises_MPa'], a['plastic_strain_pct']
        if r['updates'] != 24000 or r['run']['mode'] != 'joint': why.append('not a full joint run')
        if not (b/'received'/name/'checkpoint.pt').exists(): why.append('no checkpoint')
        if v is None or not math.isfinite(v['relative_l2_pct']) or v['relative_l2_pct'] >= 100: why.append('stress')
        if e is not None and not math.isfinite(e['relative_l2_pct']): why.append('strain')
        if not a['displacement_pct'] <= 2*o['relative_pct']: why.append('displacement')
        bad += bool(why); s = r['seconds']
        print('REVIEW' if why else 'OK', name, f"disp {a['displacement_pct']:.3f}% {a['displacement_mm']:.4f}mm (displacement only {o['relative_pct']:.3f}% {o['rmse_mm']:.4f}mm)",
              'stress', v and f"{v['relative_l2_pct']:.2f}% rmse {v['rmse']:.2f} max {v['abs_max_error']:.1f}MPa", 'strain', e and f"{e['relative_l2_pct']:.2f}% rmse {e['rmse']:.2f}pp", f"{(s['train']+s['validation'])/3600:.2f}h {r['peak_mib'] or 0:.0f}MiB", *why)
sys.exit(1 if bad else 0)
