"""Preclaim the long E10 replay on the spare CPU. record() opens run.json exclusively before first inference."""
from replay36 import torch, OUT, replay

if __name__ == '__main__':
    assert __debug__ and not (OUT/'E10/run.json').exists()
    torch.set_num_threads(1)
    replay('E10')
