import math
from pathlib import Path
import pytest
import torch
from unit36 import set_unit

def test_scale_increment_only():
    x=torch.ones(2,3,3,requires_grad=True)
    backbone=torch.nn.Identity()
    set_unit(backbone,.25)
    pred=x.detach()+backbone(x)
    assert torch.all(pred==1.25)
    pred.sum().backward()
    assert torch.all(x.grad==.25)

def test_control_unmodified():
    module=torch.nn.Identity()
    set_unit(module,1)
    assert not module._forward_hooks

@pytest.mark.parametrize('value',[0,-.1,math.nan,math.inf])
def test_bad_scale(value):
    with pytest.raises(AssertionError):set_unit(torch.nn.Identity(),value)
