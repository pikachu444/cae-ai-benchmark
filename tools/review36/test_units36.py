import torch
from trainunits36 import target

def test_fixed_reference_excluded():
    disp=torch.tensor([[[0.,0.,0.],[0.,0.,0.]],[[3.,2.,1.],[150.,120.,90.]]])
    item=dict(ar={'body':torch.tensor([True,False])},targets={'displacement':disp})
    value=target(item,{'position':(torch.zeros(3),torch.tensor([3.,2.,1.]))},False)
    assert value.shape==(1,1,3) and (value==1).all()

def test_solid_units():
    m=torch.tensor([10.,2.,5.])
    s=torch.tensor([.15,.3,.75])
    u=m[None]+s
    assert torch.allclose(target(dict(u=u),dict(u=(m,s)),True),torch.ones(1,3).double())
