import pytest, torch
from replay36 import moments
from aggregate36 import summarize
from signal36 import unit
from nemo8.reference import future_label, standard, physical, loss
from dynamic10 import absolute_future
from shared16 import Direct, LOCAL

def test_signal():
    assert unit([dict(energy=1,n=2),dict(energy=3,n=14)])==.5
    with pytest.raises(AssertionError):
        unit([dict(energy=0,n=14)])

def test_amp():
    a=torch.tensor([[0.,0.,2.]])
    b=torch.tensor([[0.,0.,1.]])
    out=summarize([moments(b,a),moments(b,a)])
    assert out['amp']==.5 and out['pooled_pct']==50 and out['z_frac']==1

def test_loss_and_j():
    pos=torch.tensor([[5.,7.,10.]])
    disp=torch.arange(39).reshape(13,1,3).float()
    stats=(pos,torch.tensor([47.,31.,22.]))
    assert [future_label(i,12) for i in (1,4,12)]==[0.,.25,11/12]
    for i in range(1,13):
        y=absolute_future(disp,pos,i)
        t=standard(y,stats)
        assert torch.allclose(physical(t,stats)-pos,disp[i])
        assert torch.isclose(loss(torch.zeros_like(t),t),(disp[i]/stats[1]).square().mean())

def test_clock_real_adapter():
    class Capture(torch.nn.Module):
        def forward(self,local_embedding,local_positions,geometry,global_embedding):
            assert torch.equal(local_positions,geometry)
            assert torch.equal(local_embedding[:,:,:3],geometry)
            assert torch.equal(global_embedding.flatten(),torch.arange(27).float())
            return local_embedding[:,:,3:4].expand(-1,-1,3)
    net=Direct.__new__(Direct)
    torch.nn.Module.__init__(net)
    net.name='geotransolver'
    net.n_local,net.n_design,net.horizon=LOCAL,27,12
    net.net=Capture()
    x=torch.ones(3,3)
    for j in range(1,13):
        y=net(x,torch.zeros(3,LOCAL),torch.arange(27).float(),frame=j)
        assert torch.allclose(y-x,torch.full_like(x,(j-1)/12),atol=1e-6)


def test_two_workers_do_not_share_e10():
    from replay36 import assigned
    solo=assigned(["--development"])
    paired=assigned(["--development","--separate-e10"])
    assert set(paired)=={"E07","E08","E09"}
    assert tuple(paired)+("E10",)==solo
