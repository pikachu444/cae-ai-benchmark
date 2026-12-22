"""Resolve only requested PhysicsNeMo re-exports without importing unrelated diffusion and grid kernels."""

import ast
import importlib
import importlib.util
import sys
from pathlib import Path


def defer(parent, name):
    full = parent.__name__ + "." + name
    spec = importlib.util.find_spec(full)
    assert spec and spec.submodule_search_locations and full not in sys.modules
    package = importlib.util.module_from_spec(spec)
    exports = {}
    for item in ast.parse(Path(spec.origin).read_bytes()).body:
        if isinstance(item, ast.ImportFrom) and item.level == 1 and item.module:
            for symbol in item.names:
                exports[symbol.asname or symbol.name] = (item.module, symbol.name)

    def resolve(key):
        if key not in exports:
            raise AttributeError(key)
        mod, n = exports[key]
        target = getattr(importlib.import_module(full + "." + mod), n)
        setattr(package, key, target)
        return target

    package.__getattr__ = resolve
    sys.modules[full] = package
    setattr(parent, name, package)
    return package


def setup():
    import physicsnemo

    assert physicsnemo.__version__ == "2.3.0"
    models = defer(physicsnemo, "models")
    nn = defer(physicsnemo, "nn")
    defer(nn, "module")
    defer(models, "meshgraphnet")
