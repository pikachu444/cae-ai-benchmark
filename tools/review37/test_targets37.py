import torch
from targets37 import RMS,lite,targets

def test_rms_weights_each_component():
    m=RMS()
    m.add(torch.tensor([2.]))
    m.add(torch.zeros(3))
    assert m.value()==1

def test_lite_clock():
    n=dict(mu=torch.zeros(3,3),s=torch.tensor([0.,1.,2.]))
    a=torch.ones(2,1,3)
    a[1]*=2
    assert (lite(a,n,False)==1).all()

def test_lite_solid():
    n=dict(mu=torch.ones(1,3),s=torch.tensor([4.]))
    assert (lite(torch.ones(10,3)*5,n,True)==1).all()

def test_second_difference():
    a=torch.ones(3,3)
    assert (targets(a,2*a,3*a)==0).all()
