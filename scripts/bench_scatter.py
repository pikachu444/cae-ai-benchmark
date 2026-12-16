"""Time the non-native MeshGraphNet edge aggregation, including backward.

From the checkout with PYTHONPATH=src, run python -m scripts.bench_scatter.
"""
import argparse
from time import perf_counter

import torch

from crashbench.models.baselines._scatter import fallback_scatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:<index>")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=3289)
    parser.add_argument("--channels", type=int, default=192)
    parser.add_argument("--reduce", choices=["sum", "mean"], default="sum")
    args = parser.parse_args()
    if min(args.steps, args.nodes, args.channels) < 1:
        parser.error("steps, nodes and channels must be positive")

    torch.set_num_threads(min(2, torch.get_num_threads()))
    device = torch.device(args.device)
    scatter = fallback_scatter()
    rng = torch.Generator(device=device).manual_seed(42)
    # Approximately four directed incoming edges per node on a shell grid.
    dest = torch.randint(args.nodes, (4 * args.nodes,), device=device, generator=rng)
    edges = torch.randn(len(dest), args.channels, device=device, generator=rng, requires_grad=True)
    upstream = torch.randn(args.nodes, args.channels, device=device, generator=rng)

    def step():
        output = scatter(edges, dest, dim=0, dim_size=args.nodes, reduce=args.reduce)
        torch.autograd.grad(output, edges, upstream)

    for _ in range(5):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(args.steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    print(f"backend={scatter.__module__} device={device} reduce={args.reduce} "
          f"edges={len(dest)} channels={args.channels} steps={args.steps} "
          f"forward_backward_ms={elapsed * 1000 / args.steps:.3f} "
          f"edges_per_second={len(dest) * args.steps / elapsed:.0f}")


if __name__ == "__main__":
    main()
