from types import SimpleNamespace
import pytest
import torch
from unit37 import install, MODELS

@pytest.mark.parametrize("model",MODELS)
def test_raw_head(model):
    class Raw(torch.nn.Module):
        def forward(self,x):
            return (x, x+3) if model=="figconvunet" else x
    module=Raw()
    net=SimpleNamespace(name=model,net=SimpleNamespace(net=module),horizon=12)
    x=torch.ones(4,36,requires_grad=True)
    install(net,.05)
    result=module(x)
    if model=="figconvunet":
        assert torch.equal(result[1],x+3)
        result=result[0]
    torch.testing.assert_close(result,x*.05)
    result.sum().backward()
    torch.testing.assert_close(x.grad,torch.ones_like(x)*.05)
    with pytest.raises(AssertionError): install(net,.05)

def test_geo_exclusion():
    with pytest.raises(AssertionError):install(SimpleNamespace(name="geotransolver"),1)
