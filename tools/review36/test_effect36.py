import torch
from effect36 import groups

def test_component_partition():
    u=torch.arange(18.).reshape(2,3,3)
    y=torch.ones_like(u)
    r={(a,i):v for a,i,v in groups(u,y,torch.tensor([1,2,3]),torch.tensor([True,False,True]))}
    assert ("part",2) not in r
    assert {k for k in r if k[0]=="ms"}=={("ms",2),("ms",4)}
    for c in ("sse","est","n","ref"):
        assert r["all",0][c]==r["ms",2][c]+r["ms",4][c]==r["part",1][c]+r["part",3][c]
