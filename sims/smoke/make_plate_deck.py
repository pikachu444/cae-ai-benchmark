"""Tiny smoke-test deck: 10x10 shell plate (100 elements) driven edge-first into a rigid wall.

Units: mm, tonne, s, N, MPa. LS-DYNA keyword format (readable by OpenCourant/OpenRadioss starter
and by LS-DYNA itself, so the same deck can be cross-checked later).
"""
from pathlib import Path

N = 10            # elements per side
L = 100.0         # plate size [mm]
T = 1.0           # thickness [mm]
V = 10000.0       # initial speed toward wall [mm/s] = 10 m/s
GAP = 1.0         # initial gap to wall [mm]

out = Path(__file__).with_name("plate.k")
lines = ["*KEYWORD", "*TITLE", "smoke plate edge impact on rigid wall",
         "*CONTROL_TERMINATION", f"{0.003:10.4g}",
         "*DATABASE_BINARY_D3PLOT", f"{1.0e-4:10.4g}",
         "*DATABASE_GLSTAT", f"{1.0e-5:10.4g}",
         "*PART", "plate", f"{1:10d}{1:10d}{1:10d}",
         "*SECTION_SHELL", f"{1:10d}{2:10d}{0.8333:10.4f}{5:10d}",
         f"{T:10.3f}{T:10.3f}{T:10.3f}{T:10.3f}",
         "*MAT_PLASTIC_KINEMATIC",
         f"{1:10d}{7.85e-9:10.3e}{2.1e5:10.4g}{0.3:10.3f}{250.0:10.3f}{1000.0:10.3f}{0.0:10.3f}",
         f"{0.0:10.3f}{0.0:10.3f}{0.0:10.3f}",
         "*NODE"]
nid = {}
k = 0
for j in range(N + 1):
    for i in range(N + 1):
        k += 1
        nid[i, j] = k
        # plate lies in the x-z plane; leading edge at x = 0 hits the wall at x = -GAP
        lines.append(f"{k:8d}{i * L / N:16.6f}{0.0:16.6f}{j * L / N:16.6f}")
lines.append("*ELEMENT_SHELL")
e = 0
for j in range(N):
    for i in range(N):
        e += 1
        lines.append(f"{e:8d}{1:8d}{nid[i, j]:8d}{nid[i + 1, j]:8d}{nid[i + 1, j + 1]:8d}{nid[i, j + 1]:8d}")
lines.append("*SET_NODE_LIST")
lines.append(f"{1:10d}")
ids = list(range(1, k + 1))
for s in range(0, len(ids), 8):
    lines.append("".join(f"{x:10d}" for x in ids[s:s + 8]))
lines += ["*INITIAL_VELOCITY", f"{1:10d}", f"{-V:10.1f}{0.0:10.1f}{0.0:10.1f}"]
lines += ["*RIGIDWALL_PLANAR", f"{0:10d}",
          f"{-GAP:10.3f}{0.0:10.3f}{0.0:10.3f}{0.0:10.3f}{0.0:10.3f}{0.0:10.3f}{0.0:10.3f}"]
lines.append("*END")
out.write_text("\n".join(lines) + "\n")
print(f"wrote {out} nodes={k} shells={e}")
