import glob, os, subprocess, sys, tarfile
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zarr==3.1.6", "vtk"], check=True)
bundle, = glob.glob("/kaggle/input/**/e02_fe.bundle", recursive=True)
root = Path("/kaggle/temp"); root.mkdir(exist_ok=True)
with tarfile.open(bundle) as t:
    t.extractall(root)
home = root / "e02"
tools = home / "OpenCourant/exec"
for p in tools.iterdir():
    p.chmod(0o755)
env = dict(os.environ, E02_HOME=str(home), E02_REF=str(home / "ref"), OPENCOURANT=str(home / "OpenCourant"),
           E02_JOBS=str(os.cpu_count()), PYTHONPATH="")
# The solver sets its own library path, so put the missing runtimes beside the ones it already searches.
missing = subprocess.run(["ldd", str(tools / "engine_linux64_gf")], capture_output=True, text=True).stdout
print(os.cpu_count(), missing, flush=True)
for so in (home / "lib").iterdir():
    if f"{so.name} => not found" in missing:
        (home / "OpenCourant/extlib/h3d/lib/linux64" / so.name).write_bytes(so.read_bytes())
subprocess.run([sys.executable, "-Bu", str(home / "solve12.py")], env=env, cwd=home)
out = Path("/kaggle/working")
with tarfile.open(out / "e02_stores.tar", "w") as t:
    for name in ("stores", "results"):
        if (home / name).exists():
            t.add(home / name, arcname=name)
for log in (home / "work").glob("*/*.log"):
    (out / f"{log.parent.name}_{log.name}").write_bytes(log.read_bytes()[-20000:])
print(len(list((home / "stores").glob("*.zarr/.verified"))), "of 12 verified")
