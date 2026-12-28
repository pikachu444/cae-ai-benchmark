"""Offline integration check. No SSH, GPU, submission or change to production records."""
import tempfile, shutil
from unittest.mock import patch
import dataset as ds, cloud42 as cc, render24 as rr
from dataset import read,sha,dump,folder,scope,BASE,old,jobs
from pack42 import build,choose,allowed,CLOUD
def test_live():
    q=jobs()
    results={f.stem:read(f) for f in (BASE/'verified').glob('*.json')}
    st=read(BASE/'current.json')
    combined,events=rr.combined(q,st,results)
    assert 102==combined['local_outstanding']+combined['cloud_outstanding']+combined['verified']+len(combined['review'])
    assert len(set(results)&set(old))==4
    reserved=set(combined['kaggle'])
    assert st['current'] not in reserved
    assert all(not cc.free(j) for j in q if j['id'] in results.keys()|reserved)
    assert 18==len({i['id'] for pair in allowed() for i in choose(pair)})
    for pair in allowed():
        batch=choose(pair)
        src,meta,info=build(batch)
        assert meta['is_private'] and not meta['enable_internet'] and all(j['id'] not in old for j in batch)
        assert len(batch)==len(info['targets'])
        if (CLOUD/info['slug']/'batch.json').exists():
            assert info==read(CLOUD/info['slug']/'batch.json')
    print('coverage',combined['verified'],combined['local_outstanding'],combined['cloud_outstanding'],'active',st['current'])
def test_roundtrip():
    original=next(j for j in jobs() if j['id']=='long39-lite-5M-E01-24k')
    src=folder(original)
    # A copy of one actual trace is used to exercise the protocol in a temporary test workspace.
    with tempfile.TemporaryDirectory() as raw:
        root=ds.Path(raw)
        with patch.object(ds,'BASE',root),patch.object(cc,'BASE',root),patch.object(cc,'CLOUD',root/'kaggle'),patch.object(cc,'cmd',side_effect=AssertionError('offline only')):
            key='offline-fixture';slug='cae-long42-test'
            j=dict(original,id=key)
            assert folder(j).is_relative_to(root)
            a=scope(j);d=root/'kaggle'/slug;f=folder(j);incoming=f/'incoming'
            d.mkdir(parents=True);incoming.mkdir(parents=True)
            (f/'STOP').write_text('Kaggle '+slug)
            (d/'train.py').write_text('test only')
            target=dict(id=key,slot=0,payload='fixture')
            dump(root/'current.json',dict(current='unrelated'))
            dump(d/'batch.json',dict(slug=slug,targets=[target],sha256=sha(d/'train.py')))
            shutil.copyfile(src.parent/'application.json',a/'application.json')
            job=dict(id=key,spec=j['spec'],updates=24000)
            dump(a/'plan.json',dict(application=sha(a/'application.json'),jobs={key:job}))
            r=read(src/'result.json')
            cfg=dict(job,plan=sha(a/'plan.json'),started=r['started'],machine='Kaggle T4',device='T4',
                     slug=slug,entry=j['entry'],manifest=j['manifest'],payload='fixture',slot=0)
            dump(incoming/'run.json',cfg)
            dump(incoming/'result.json',dict(r,id=key,config_sha256=sha(incoming/'run.json'),machine=cfg['machine']))
            for n in ['fields.pt','checkpoint.pt']:shutil.copyfile(src/n,incoming/n)
            checks={key+'/'+n.name:sha(n) for n in incoming.iterdir()}
            response=dict(state='COMPLETE',version=1,private=True,checks=checks)
            dump(d/'state.json',response)
            with patch.object(cc,'jobs',return_value=[j]):
                for repeat in range(2):assert cc.collect(d,response)['state']=='VERIFIED'
                assert len(list((root/'verified').glob('*.json')))==1
                assert read(root/'verified'/(key+'.json'))['slug']==slug
                assert ds.verify(j)==read(root/'verified'/(key+'.json'))
                with (f/'kaggle'/'fields.pt').open('ab') as fp:fp.write(b'invalid')
                try:cc.collect(d,response)
                except AssertionError:pass
                else:raise AssertionError('wrong digest accepted')
                assert not cc.free(j)
    print('isolated collection, repeated receipt and damaged file checks passed')
if __name__=='__main__':
    test_live()
    test_roundtrip()
