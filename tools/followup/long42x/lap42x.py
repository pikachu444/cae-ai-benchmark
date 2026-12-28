"""Laptop side of the extra Kaggle runs. Called over SSH, one action per call, prints one REPLY line.

It never starts, stops or changes a training. The two scheduled programs keep running unchanged:
  queue24.py skips a run whose folder holds STOP with the Kaggle batch name;
  cloud42.py keeps the two Crashtral sizes of example 09, which are never offered here.
A batch appears under long42/kaggle only when it is finished and checked, because cloud42.py allows
one unfinished batch there. queue24.py was started before other models were allowed on Kaggle and
would reject their receipt, so a receipt is written only after its queue has passed the run.
"""
import json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, os.environ['CAE_LONG42'])
import dataset as ds
from dataset import BASE, ROOT, folder, scope, jobs, old, read, sha, dump, stamp
MINE = Path(__file__).resolve().parent
CLOUD = BASE/'kaggle'
LITE = {'long42-lite-%s-%s-24k' % (m, e) for m in ('5M', '29M') for e in ('E04','E06','E08','E09','E8','E9','01','02','09')}


def held():
    return any((d/'STOP').exists() for d in (BASE, ROOT, ROOT/'control26', MINE))


def look():
    """Runs that nobody has taken, with the laptop's planned seconds before it gets there."""
    st = read(BASE/'current.json'); q = jobs(); order = [j['id'] for j in q]
    fresh = time.time()-ds.datetime.fromisoformat(st['at']).timestamp() < 180
    ok = fresh and not held() and st['current'] in order and st['stage'] not in ('stopped', 'finished', 'review')
    rows = []; ahead = 0
    if ok:
        at = order.index(st['current'])
        for j in q[at:]:
            taken = j['id'] in old or folder(j).exists() or (BASE/'verified'/(j['id']+'.json')).exists()
            if j['id'] == st['current']:
                ahead += j['seconds']*(1-st['step']/24000); continue
            if not taken:
                if j['id'] not in LITE:
                    rows.append(dict(id=j['id'], ex=j['ex'], model=j['model'], seconds=j['seconds'], ahead=ahead))
                ahead += j['seconds']
    return dict(ok=ok, current=st['current'], step=st['step'], stage=st['stage'], rows=rows, total=ahead,
                verified=len(list((BASE/'verified').glob('*.json'))), review=st['review'])


def reserve(slug, need, *ids):
    """Take the runs for one batch. The laptop must be at least `need` planned seconds away from each."""
    assert slug.startswith('cae-long42-x') and not (CLOUD/slug).exists()
    now = look(); rows = {r['id']: r for r in now['rows']}; by = {j['id']: j for j in jobs()}
    assert now['ok'] and all(i in rows and rows[i]['ahead'] >= float(need) for i in ids)
    done = []
    try:
        for i in ids:
            d = folder(by[i]); d.mkdir()
            with (d/'STOP').open('x', encoding='utf8') as f: f.write('Kaggle '+slug+'\n')
            done.append(i)
    finally:
        dump(MINE/slug/'reserved.json', dict(at=stamp(), ids=done, slug=slug))
    assert read(BASE/'current.json')['current'] not in ids
    return dict(ids=done, at=stamp())


def deliver(slug):
    """Files wait in long42x/<slug>/. Check them as cloud42.py does, then file them in the ledger."""
    src = MINE/slug; info = read(src/'batch.json'); state = read(src/'state.json'); by = {j['id']: j for j in jobs()}
    assert info['slug'] == slug and sha(src/'train.py') == info['sha256']
    for t in info['targets']:
        j = by[t['id']]; d = folder(j); out = d/'kaggle'
        assert (d/'STOP').read_text().strip() == 'Kaggle '+slug
        if not out.exists():
            shutil.move(str(src/'files'/t['id']), str(out))
        for n in ('run.json', 'result.json', 'fields.pt', 'checkpoint.pt'):
            assert sha(out/n) == state['checks'][t['id']+'/'+n]
        item = ds.verify(j, dict(t, slug=slug))
        dump(src/'receipts'/(j['id']+'.json'), item)
    tmp = MINE/('.'+slug); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir()
    for n in ('batch.json', 'kernel-metadata.json', 'train.py', 'state.json'): shutil.copyfile(src/n, tmp/n)
    if not (CLOUD/slug).exists(): tmp.rename(CLOUD/slug)
    return settle()


def settle():
    """Write the receipts whose run the laptop queue has already passed."""
    st = read(BASE/'current.json'); q = jobs(); order = [j['id'] for j in q]; by = {j['id']: j for j in q}
    gone = order.index(st['current']) if st['current'] in order else len(order)
    wrote, wait = [], []
    for f in sorted(MINE.glob('cae-long42-x*/receipts/*.json')):
        i = f.stem; target = BASE/'verified'/f.name
        if target.exists(): continue
        if not (CLOUD/f.parent.parent.name).exists(): continue
        if order.index(i) >= gone: wait.append(i); continue
        item = read(f)
        assert ds.verify(by[i], dict(next(t for t in read(f.parent.parent/'batch.json')['targets'] if t['id'] == i), slug=f.parent.parent.name)) == item
        dump(target, item); wrote.append(i)
    if wrote: (BASE/'refresh').touch()
    return dict(wrote=wrote, waiting=wait)


if __name__ == '__main__':
    assert __debug__
    name, *rest = sys.argv[1:]
    print('REPLY42 '+json.dumps(dict(look=look, reserve=reserve, deliver=deliver, settle=settle)[name](*rest)))
