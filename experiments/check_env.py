"""Environment sanity check: GPU, matmul, PhysicsNeMo model imports."""
import importlib
import time

import torch

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"vram free {free/2**30:.2f} / total {total/2**30:.2f} GiB")
    a = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize(); t = time.time()
    for _ in range(10):
        c = a @ a
    torch.cuda.synchronize()
    print(f"matmul 2048^2 x10: {time.time()-t:.3f}s, checksum {c.float().mean().item():.4f}")

import physicsnemo
print("physicsnemo", physicsnemo.__version__)

for mod, name in [
    ("physicsnemo.models.meshgraphnet", "MeshGraphNet"),
    ("physicsnemo.models.transolver", "Transolver"),
]:
    try:
        cls = getattr(importlib.import_module(mod), name)
        print("OK  ", mod, name)
    except Exception as e:  # noqa: BLE001
        print("FAIL", mod, name, type(e).__name__, e)

# tiny forward pass of MeshGraphNet on GPU
try:
    from physicsnemo.models.meshgraphnet import MeshGraphNet
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = MeshGraphNet(input_dim_nodes=4, input_dim_edges=3, output_dim=3,
                     processor_size=2, hidden_dim_processor=32).to(dev)
    n, e = 50, 200
    src = torch.randint(0, n, (e,)); dst = torch.randint(0, n, (e,))
    try:
        import torch_geometric  # noqa: F401
        from torch_geometric.data import Data
        g = Data(edge_index=torch.stack([src, dst]), num_nodes=n).to(dev)
        backend = "pyg"
    except ImportError:
        import dgl
        g = dgl.graph((src, dst), num_nodes=n).to(dev)
        backend = "dgl"
    out = m(torch.randn(n, 4, device=dev), torch.randn(e, 3, device=dev), g)
    print("MeshGraphNet forward OK", backend, tuple(out.shape))
except Exception as e:  # noqa: BLE001
    print("MeshGraphNet forward FAIL", type(e).__name__, e)

for pkg in ["numpy", "pyvista", "meshio", "zarr", "matplotlib", "pandas", "h5py", "warp", "torch_geometric"]:
    try:
        print(pkg, importlib.import_module(pkg).__version__)
    except Exception as e:  # noqa: BLE001
        print(pkg, "missing", type(e).__name__)
