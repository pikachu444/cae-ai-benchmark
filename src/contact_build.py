"""C3. Pin one audited finite two-sided contact solver. No FE data are opened."""

from context import P, H, V, record, rd, sha, dump, now
import subprocess
import ctypes as ct

DEST = V / "out/review6/contact"
SRC = V / "src/contact_v6"
UPSTREAM = H / "src/hidennbench/solvers"
ORIGINAL = V / "conf/unseen.json"


def compile_contact(source, target, flags, probe=False):
    command = flags + ["-I", str(UPSTREAM)]
    if probe:
        command += ["-include", str(source), str(SRC / "probe.cpp")]
    else:
        command.append(str(source))
    subprocess.run(command + ["-o", str(target)], check=True)


def probes(library):
    function = ct.CDLL(str(library)).test_platen
    function.argtypes = [ct.c_double, ct.c_double, ct.POINTER(ct.c_double)]
    function.restype = ct.c_double
    outputs = {}
    for name, x, z in [
        ("front", 0.4, 0.5),
        ("back", 0.4, -0.5),
        ("far", 0.4, -10.0),
        ("edge", 2.7, -0.4),
        ("outside", 4.0, -0.4),
    ]:
        values = (ct.c_double * 4)()
        reaction = function(x, z, values)
        assert abs(reaction + values[1]) < 1.0e-9
        outputs[name] = dict(
            force_x_kN=values[0], force_z_kN=values[1], penetration_mm=values[2], energy_J=values[3]
        )
    return outputs


def main():
    old = rd(ORIGINAL)
    source = SRC / "impact_assembly.cpp"
    base = UPSTREAM / "impact_assembly.cpp"
    shell = UPSTREAM / "impact_shell.cpp"
    settings = old["settings"]
    for path in [base, shell]:
        if sha(path) != settings["solver_src"][path.name]:
            raise RuntimeError(path)
    flags = settings["compiler"]
    version = subprocess.check_output([flags[0], "--version"], text=True).splitlines()[0]
    if version != settings["compiler_version"]:
        raise ValueError("compiler changed")
    settings["solver_src"][source.name] = sha(source)
    settings["solver_src"]["unseen_eval.py"] = sha(V / "src/unseen_eval.py")
    config = dict(
        original=sha(ORIGINAL), compiler=version, settings=settings, probe=sha(SRC / "probe.cpp")
    )
    record(DEST, config)
    results = {}
    for tag, src in (("before", base), ("after", source)):
        binary = DEST / (tag + "_probe.so")
        compile_contact(src, binary, flags, True)
        results[tag] = probes(binary)
    after = results["after"]
    assert results["before"]["far"]["force_z_kN"] > 0
    assert after["front"] == results["before"]["front"]
    assert after["front"]["force_z_kN"] == -after["back"]["force_z_kN"] == 32
    assert after["back"]["energy_J"] == after["front"]["energy_J"] == 8
    assert after["edge"]["force_x_kN"] > 0 and after["edge"]["force_z_kN"] < 0
    assert all(value == 0 for name in ("far", "outside") for value in after[name].values())
    library = DEST / "v6.so"
    compile_contact(source, library, flags)
    getattr(ct.CDLL(str(library)), "assembly")
    dump(DEST / "synthetic.json", results)
    dump(
        DEST / "lock.json",
        dict(
            locked=now(),
            original=sha(ORIGINAL),
            lib=sha(library),
            settings=settings,
            designs=old["designs"],
            run=sha(DEST / "run.json"),
            probes=sha(DEST / "synthetic.json"),
        ),
    )
    print("verified", sha(library), results)


if __name__ == "__main__":
    main()
