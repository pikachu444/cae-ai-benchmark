"""Resolve one training domain and its paired transfer subsets."""
from crashbench.data import FIELDS


def resolve(cfg: dict, model: str | None, example: str | None, pair: str | None,
            stage: str | None, n: int | str | None) -> dict:
    """Apply CLI selectors and validate the resolved experiment."""
    model = model or cfg["model"]
    cfg["model"] = model
    models = cfg.pop("models")
    if model not in models:
        raise ValueError(f"select a model from {list(models)}")
    cfg["model_args"] = models[model]
    regime = cfg["regime"]
    if regime != "transfer" and any(v is not None for v in (pair, stage, n)):
        raise ValueError("--pair, --stage and --n apply only to transfer")
    if regime != "specialist" and example is not None:
        raise ValueError("--example applies only to specialist runs")
    if regime == "specialist":
        example = example or cfg["examples"][0]
        if example not in cfg["examples"]:
            raise ValueError(f"unknown specialist {example}")
        cfg["examples"] = [example]
        suffix = example
    elif regime == "generalist":
        suffix = "all"
    elif regime == "transfer":
        pairs = cfg.pop("pairs")
        if pair not in pairs:
            raise ValueError(f"select --pair from {list(pairs)}")
        source, target = pairs[pair]
        if stage not in cfg.pop("stages"):
            raise ValueError("select pretrain, finetune, or scratch")
        cfg.update(stage=stage, source=source, examples=source if stage == "pretrain" else [target])
        suffix = f"{pair}_{stage}"
        if stage == "pretrain" and n is not None:
            raise ValueError("--n is for target runs only")
        if stage != "pretrain":
            if n not in cfg["sizes"]:
                raise ValueError(f"select n from {cfg['sizes']}")
            cfg["limit"] = None if n == "all" else n
            suffix += f"_{n}"
            other = "scratch" if stage == "finetune" else "finetune"
            cfg["counterpart"] = f"{model}_transfer_{pair}_{other}_{n}"
        if stage == "finetune":
            cfg["initialize"] = f"{model}_transfer_{pair}_pretrain"
    else:
        raise ValueError(f"unknown regime {regime}")
    cfg["name"] = f"{model}_{regime}_{suffix}"
    if cfg.get("finetune", {}).get("mode") == "lora":
        if stage == "finetune":
            cfg["name"] += "_lora"
        elif stage == "scratch":
            cfg["counterpart"] += "_lora"
    if (cfg.get("max_steps") is None and cfg.get("stop", "time_budget") == "time_budget"
            and cfg["minutes"] <= 0) or cfg["rollout_steps"] < 1:
        raise ValueError("budget and rollout length must be positive")
    if cfg.get("data", {}).get("static"):
        if cfg["weights"].get("displacement", 0) <= 0:
            raise ValueError("static training requires a positive displacement weight")
        cfg["weights"] = {"displacement": cfg["weights"]["displacement"]}
    elif set(cfg["weights"]) != set(FIELDS) or min(cfg["weights"].values()) < 0 or not sum(cfg["weights"].values()):
        raise ValueError("supply nonnegative field weights with at least one positive value")
    if cfg.get("stop") == "convergence":
        # Legacy Python clients select time mode by overriding the resolved minutes.
        cfg["profile_minutes"] = cfg.get("minutes")
    return cfg


