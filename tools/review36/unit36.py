"""Reparameterize the existing per-node XYZ residual. No change to loss, time code or optimizer."""
import math
import random

def set_unit(net,scale):
    assert math.isfinite(scale) and scale>0
    if scale!=1:
        # GeoTransolver returns the increment. Direct.forward adds x only after this hook.
        def change(module,inputs,value):
            assert value.shape[-1]==3
            return value*scale
        net.register_forward_hook(change)

def initialize(root,app,spec,device):
    from injection29 import attach,signature,schedule
    from shell36 import Shell16
    args=app['experiment']
    meta=app['examples'][spec['ex']]
    settings=app['selection29']
    assert spec['model']=='geotransolver' and spec['track']=='p1_dynamic'
    assert spec['role']=='comparison' and spec['ex'] in ('E07','E09')
    assert spec['rate']==.00005 and spec['updates']==8000 and spec['batch']==1
    assert args['arm'] in ('original','rms') and args['reference']==settings['jobs'][args['reference']['id']]
    source=args['reference']
    assert source['id'] in settings['scaled'] and source['ex']==spec['ex']
    assert settings['decisions']['geotransolver']=='adopt'
    for k in ('batch','model','updates','rate','track'):
        assert spec[k]==source[k]
    s=spec['seed']
    assert s in (41,42) and (s==42 or args['arm']=='rms')
    trial=Shell16(root/'cases',spec,device,meta['geometry'])
    profile=settings['profiles'][spec['ex']]
    assert profile['train_ids']==meta['train'] and not set(meta['val'])&set(meta['train'])
    assert profile['train_digest']==args['data']==meta['files'][spec['ex']+'.pt']
    attach(trial,profile,'global_z')
    initial=signature(trial.model)
    assert trial.order.getstate()==random.Random(s).getstate()
    order=schedule(trial.pool,s,8000)
    assert order==args['order']
    factor=args['scale'] if args['arm']=='rms' else 1.
    set_unit(trial.model.net,factor)
    assert initial==signature(trial.model)
    return trial,dict(initial=initial,order=order,scale=factor,arm=args['arm'],data=args['data'],seed=s)
