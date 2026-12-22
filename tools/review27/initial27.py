"""Export initial weights only. No optimizer update and no use of pilot predictions."""
import torch
from geo24 import options,signature
from local16 import data
from context import V,rd,dump,sha,commit,now

if __name__=="__main__":
    folder=V/"out/review27"
    from shell27 import Shell16
    torch.set_num_threads(1)
    for seed in [41,42]:
        spec=dict(options("E03","control"),seed=seed)
        t=Shell16(data("E03"),spec,"cpu",{})
        assert t.samples==0
        digest=signature(t.model)
        if seed==41:
            assert set(rd(folder/"initial.json").values())=={digest}
        p=folder/f"initial27-{seed}.pt"
        assert not p.exists()
        torch.save(t.model.state_dict(),p)
        dump(p.with_suffix(".json"),dict(seed=seed,at=now(),sha=sha(p),initial=digest,
               samples=t.samples,code=commit(),spec=spec,source=sha(__file__),shell=sha(folder/"shell27.py")))
        print(seed,digest,p.stat().st_size)
