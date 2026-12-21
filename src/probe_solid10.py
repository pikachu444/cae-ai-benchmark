"""Private CPU preflight. Test every adapter on one actual training case. No optimizer updates."""

import torch, gc, sys
from context import V, commit, record, rd, dump, sha, now
from solid10 import Static
from packsolid10 import groups, B


def check(ex):
    root = (B / "out/neural10" if ex == "09" else V / "out/review10") / groups[ex]
    d = rd(root / (ex + ".json"))
    rid = d["train"][0]
    policy = V / "conf/decision_v10.json"
    item = rd(policy)
    dest = root / "preflight" / commit()[:10]
    record(
        dest,
        dict(
            policy=sha(policy),
            manifest=sha(root / "ready.json"),
            updates=0,
            split="train",
            rid=rid,
        ),
    )
    checked = []
    for name in item["audit_complete"]:
        if name == "meshgraphnet_ar":
            continue
        print(now(), name, ex, rid, flush=True)
        obj = Static(
            root,
            dict(
                ex=ex,
                model=name,
                role="main",
                batch=1,
                updates=8000,
                seed=41,
                rate=item["lr"]["anchors"][name],
            ),
            "cpu",
        )
        assert obj.meta["train"] == d["train"] and obj.meta["val"] == d["val"]
        # Avoid allocating the full backward graph for the largest ARM CPU cases.
        if ex == "E8":
            value = obj.evaluate(rid, True)
            assert torch.isfinite(value)
            value.backward()
            assert torch.isfinite(
                torch.nn.utils.clip_grad_norm_(obj.model.parameters(), 1.0)
            )
            del value
        with torch.inference_mode():
            obj.model.eval()
            u, target = obj.evaluate(rid, False)
            assert u.shape == target.shape and torch.isfinite(u).all()
            checked.append(dict(ex=ex, name=name, nodes=len(u), backward=ex == "E8"))
        del u, target, obj
        gc.collect()
    assert len(checked) == 6
    dump(dest / "checked.json", checked)
    dump(
        root / "approved_inputs.json",
        dict(
            manifest=sha(root / "ready.json"),
            verification=sha(dest / "checked.json"),
            code=commit(),
            models=6,
            tests=False,
        ),
    )


if __name__ == "__main__":
    for ex in sys.argv[1:]:
        check(ex)
